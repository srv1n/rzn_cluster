//! Stability of two runs (spec 2.10): adjusted Rand index, and the best Jaccard match of each cluster.
//!
//! The two label lists must be aligned by the caller: row `i` of one is row `i` of the other. A row that
//! either run excluded is dropped from both before scoring.

use crate::data::{Label, Labels};
use crate::error::{Error, Result, try_vec};

/// How much two runs agree.
#[derive(Debug, Clone, PartialEq)]
pub struct Stability {
    /// Adjusted Rand index over every scored row, with noise as one class of its own.
    pub ari: f64,
    /// Adjusted Rand index over the rows that are noise in neither run.
    pub ari_without_noise: f64,
    /// One entry per cluster of run A, in id order: the cluster, the cluster of run B with the highest
    /// Jaccard overlap (`None` when no cluster of B shares a row with it), and that overlap. Ties go to
    /// the lowest id in B.
    pub matches: Vec<(u32, Option<u32>, f32)>,
    /// Share of scored rows that are noise in run A.
    pub noise_a: f32,
    /// Share of scored rows that are noise in run B.
    pub noise_b: f32,
}

/// Compares two runs over the same rows. Rows excluded in either run are not scored.
///
/// ```
/// use rzn_cluster::{Label, Labels, compare};
/// let a = Labels::from_labels(&[Label::Cluster(0), Label::Cluster(0), Label::Cluster(1), Label::Noise]).unwrap();
/// let same = compare(&a, &a).unwrap();
/// assert_eq!(same.ari, 1.0);
/// assert_eq!(same.matches, vec![(0, Some(0), 1.0), (1, Some(1), 1.0)]);
/// ```
///
/// Fails when the runs have different lengths. With fewer than two scored rows the index is 1.
pub fn compare(a: &Labels, b: &Labels) -> Result<Stability> {
    let _span = tracing::info_span!("compare", n = a.len()).entered();
    if a.len() != b.len() {
        return Err(Error::LengthMismatch { expected: a.len(), got: b.len() });
    }
    let (ka, kb) = (a.n_clusters(), b.n_clusters());
    // Classes: cluster c is c, noise is k.
    let class = |l: Label, k: usize| match l {
        Label::Cluster(c) => Some(c as u64),
        Label::Noise => Some(k as u64),
        Label::Excluded => None,
    };
    let mut pairs: Vec<u64> = Vec::new();
    pairs.try_reserve_exact(a.len()).map_err(|_| Error::Alloc { bytes: a.len().saturating_mul(8) })?;
    let (mut noise_a, mut noise_b) = (0usize, 0usize);
    for i in 0..a.len() {
        if let (Some(x), Some(y)) = (class(a.get(i), ka), class(b.get(i), kb)) {
            noise_a += usize::from(x == ka as u64);
            noise_b += usize::from(y == kb as u64);
            pairs.push(x << 32 | y);
        }
    }
    let scored = pairs.len();
    pairs.sort_unstable();

    let ari = ari_of(&pairs, ka + 1, kb + 1)?;
    let mut clean = pairs.clone();
    clean.retain(|&p| p >> 32 != ka as u64 && p & 0xFFFF_FFFF != kb as u64);
    let ari_without_noise = ari_of(&clean, ka + 1, kb + 1)?;
    drop(clean);

    // Sizes of each cluster among scored rows, then the best overlap per cluster of A.
    let mut size_a = try_vec(ka + 1, 0u64)?;
    let mut size_b = try_vec(kb + 1, 0u64)?;
    for &p in &pairs {
        size_a[(p >> 32) as usize] += 1;
        size_b[(p & 0xFFFF_FFFF) as usize] += 1;
    }
    let mut best: Vec<(Option<u32>, f64)> = try_vec(ka, (None, 0.0))?;
    let mut i = 0;
    while i < pairs.len() {
        let mut j = i;
        while j < pairs.len() && pairs[j] == pairs[i] {
            j += 1;
        }
        let (x, y) = ((pairs[i] >> 32) as usize, (pairs[i] & 0xFFFF_FFFF) as usize);
        if x < ka && y < kb {
            let inter = (j - i) as f64;
            let jac = inter / ((size_a[x] + size_b[y]) as f64 - inter);
            if jac > best[x].1 {
                best[x] = (Some(y as u32), jac);
            }
        }
        i = j;
    }
    let matches = best.iter().enumerate().map(|(c, &(m, j))| (c as u32, m, j as f32)).collect();
    let frac = |n: usize| if scored == 0 { 0.0 } else { (n as f64 / scored as f64) as f32 };
    Ok(Stability { ari, ari_without_noise, matches, noise_a: frac(noise_a), noise_b: frac(noise_b) })
}

/// Adjusted Rand index (Hubert and Arabie 1985) from sorted `(class_a << 32 | class_b)` keys.
fn ari_of(sorted: &[u64], classes_a: usize, classes_b: usize) -> Result<f64> {
    let n = sorted.len() as u128;
    let c2 = |x: u128| x * x.saturating_sub(1) / 2;
    let mut ca = try_vec(classes_a, 0u128)?;
    let mut cb = try_vec(classes_b, 0u128)?;
    let mut index = 0u128;
    let mut i = 0;
    while i < sorted.len() {
        let mut j = i;
        while j < sorted.len() && sorted[j] == sorted[i] {
            j += 1;
        }
        index += c2((j - i) as u128);
        i = j;
    }
    for &p in sorted {
        ca[(p >> 32) as usize] += 1;
        cb[(p & 0xFFFF_FFFF) as usize] += 1;
    }
    let sa: u128 = ca.iter().map(|&x| c2(x)).sum();
    let sb: u128 = cb.iter().map(|&x| c2(x)).sum();
    let total = c2(n);
    if total == 0 {
        return Ok(1.0);
    }
    let expected = sa as f64 * sb as f64 / total as f64;
    let max = (sa + sb) as f64 / 2.0;
    if max == expected {
        return Ok(1.0);
    }
    Ok((index as f64 - expected) / (max - expected))
}
