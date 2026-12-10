//! Shared test helpers: fixture reader, ARI, synthetic data.
#![allow(dead_code, clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::collections::HashMap;
use std::path::PathBuf;

fn path(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/reference/data").join(format!("{name}.bin"))
}

fn read_raw(name: &str, kind: &str) -> (Vec<u8>, usize, usize) {
    let bytes = std::fs::read(path(name)).unwrap_or_else(|e| panic!("fixture {name}: {e}"));
    let nl = bytes.iter().position(|&b| b == b'\n').unwrap();
    let header = std::str::from_utf8(&bytes[..nl]).unwrap();
    let parts: Vec<&str> = header.split_whitespace().collect();
    assert_eq!(parts[0], kind, "fixture {name} has type {}", parts[0]);
    let (rows, cols) = (parts[1].parse().unwrap(), parts[2].parse().unwrap());
    let body = bytes[nl + 1..].to_vec();
    assert_eq!(body.len(), rows * cols * 4);
    (body, rows, cols)
}

/// A fixture of `f32`: (values, rows, cols).
pub fn f32s(name: &str) -> (Vec<f32>, usize, usize) {
    let (b, r, c) = read_raw(name, "f32");
    (b.chunks_exact(4).map(|x| f32::from_le_bytes([x[0], x[1], x[2], x[3]])).collect(), r, c)
}

/// A fixture of `u32`: (values, rows, cols).
pub fn u32s(name: &str) -> (Vec<u32>, usize, usize) {
    let (b, r, c) = read_raw(name, "u32");
    (b.chunks_exact(4).map(|x| u32::from_le_bytes([x[0], x[1], x[2], x[3]])).collect(), r, c)
}

/// A scalar line from expected.txt, as numbers.
pub fn expected(key: &str) -> Vec<f64> {
    let text =
        std::fs::read_to_string(PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/reference/data/expected.txt"))
            .unwrap();
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix(key).and_then(|r| r.strip_prefix(' ')) {
            return rest.split_whitespace().map(|x| x.parse().unwrap()).collect();
        }
    }
    panic!("no expectation {key}");
}

/// Adjusted Rand index of two labelings (Hubert and Arabie 1985).
pub fn ari(a: &[u32], b: &[u32]) -> f64 {
    assert_eq!(a.len(), b.len());
    let mut pairs: HashMap<(u32, u32), u64> = HashMap::new();
    let mut ca: HashMap<u32, u64> = HashMap::new();
    let mut cb: HashMap<u32, u64> = HashMap::new();
    for (&x, &y) in a.iter().zip(b) {
        *pairs.entry((x, y)).or_default() += 1;
        *ca.entry(x).or_default() += 1;
        *cb.entry(y).or_default() += 1;
    }
    let c2 = |n: u64| (n * n.saturating_sub(1) / 2) as f64;
    let index: f64 = pairs.values().map(|&n| c2(n)).sum();
    let sa: f64 = ca.values().map(|&n| c2(n)).sum();
    let sb: f64 = cb.values().map(|&n| c2(n)).sum();
    let expected = sa * sb / c2(a.len() as u64);
    let max = (sa + sb) / 2.0;
    if max == expected { 1.0 } else { (index - expected) / (max - expected) }
}

/// Deterministic xorshift values in [0, 1).
pub struct Gen(pub u64);
impl Gen {
    pub fn next(&mut self) -> f32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 40) as f32 / (1u64 << 24) as f32
    }
    /// Standard normal (Box-Muller).
    pub fn normal(&mut self) -> f32 {
        let u = self.next().max(1e-7);
        let v = self.next();
        (-2.0 * u.ln()).sqrt() * (std::f32::consts::TAU * v).cos()
    }
}

/// `n` rows of `dim` values from a mixture of `centers` Gaussians of unequal size and spread: a stand-in
/// for embedding vectors with topics. Returns (data, truth).
pub fn mixture(n: usize, dim: usize, centers: usize, spread: f32, seed: u64) -> (Vec<f32>, Vec<u32>) {
    let mut g = Gen(seed.max(1));
    let c: Vec<f32> = (0..centers * dim).map(|_| g.normal()).collect();
    let sizes: Vec<f32> = (0..centers).map(|_| 0.2 + g.next() * g.next() * 4.0).collect();
    let total: f32 = sizes.iter().sum();
    let mut data = Vec::with_capacity(n * dim);
    let mut truth = Vec::with_capacity(n);
    for _ in 0..n {
        let mut r = g.next() * total;
        let mut j = 0;
        while j + 1 < centers && r >= sizes[j] {
            r -= sizes[j];
            j += 1;
        }
        let s = spread * (0.5 + g.next());
        for t in 0..dim {
            data.push(c[j * dim + t] + s * g.normal());
        }
        truth.push(j as u32);
    }
    (data, truth)
}

/// Labels as cluster ids, `u32::MAX` for noise or excluded rows.
pub fn ids(l: &rzn_cluster::Labels) -> Vec<u32> {
    (0..l.len())
        .map(|i| match l.get(i) {
            rzn_cluster::Label::Cluster(c) => c,
            _ => u32::MAX,
        })
        .collect()
}
