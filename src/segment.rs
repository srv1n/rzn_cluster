//! Topic segments: TextTiling (Hearst 1997) on passage embeddings (spec 2.9).
//!
//! For each gap between consecutive kept passages the similarity is the cosine between the mean of the
//! `window` passages before it and the mean of the `window` after it (windows are cut short at the ends
//! of the transcript). The depth of a gap is how far the similarity falls below the nearest peak on each
//! side. A gap is a boundary when its depth is above rounding noise (1e-9) and above `mean - cutoff * std` of all depths
//! (population standard deviation). Boundaries closer than `min_len` passages are resolved in favour of
//! the deeper gap; a segment longer than `max_len` is split at its deepest allowed gap.
//!
//! Rows are compared as unit vectors whatever the metric. Excluded rows (spec 2.11) are skipped: they
//! stay inside the segment of the previous kept passage and never start one. Exact duplicates are not
//! collapsed, because order matters in a transcript.

use crate::data::Vectors;
use crate::error::{Error, Result, invalid, try_vec};
use std::collections::BTreeSet;

/// A gap shallower than this is rounding noise (identical passages give similarities that differ by 1e-16).
const MIN_DEPTH: f64 = 1e-9;

/// Parameters of [`segment`].
#[derive(Debug, Clone, PartialEq)]
pub struct SegmentParams {
    /// Passages on each side of a gap that are averaged. At least 1.
    pub window: usize,
    /// A gap is a boundary when its depth exceeds `mean - cutoff * std` of the depths. Hearst's two
    /// settings are 1 (more boundaries) and 0.5. Any finite value is allowed.
    pub cutoff: f64,
    /// Least number of kept passages in a segment. At least 1.
    pub min_len: usize,
    /// Segments longer than this many kept passages are split at their deepest gap that keeps both parts
    /// at least `min_len` long. `None` for no limit.
    pub max_len: Option<usize>,
}

/// The defaults were fixed on the Lex Fridman transcripts (`docs/ALGORITHMS.md`, section S10): window 1, cutoff
/// -1 (a gap must be one standard deviation deeper than the mean), `min_len` 2, no `max_len`.
impl Default for SegmentParams {
    fn default() -> Self {
        SegmentParams { window: 1, cutoff: -1.0, min_len: 2, max_len: None }
    }
}

/// Splits one transcript's passage vectors, in order, into topic segments.
///
/// Returns the row index at which each segment starts, ascending. The first entry is always 0. A
/// transcript with fewer than two kept passages is one segment.
///
/// ```
/// use rzn_cluster::{Metric, SegmentParams, Vectors, segment};
/// let mut data = Vec::new();
/// for i in 0..12 {
///     data.extend_from_slice(if i < 6 { &[1.0, 0.1, 0.0] } else { &[0.0, 0.1, 1.0] });
/// }
/// let v = Vectors::new(&data, 3, Metric::Cosine).unwrap();
/// let p = SegmentParams { window: 2, cutoff: 0.5, min_len: 2, max_len: None };
/// assert_eq!(segment(&v, &p).unwrap(), vec![0, 6]);
/// ```
pub fn segment(passages: &Vectors, p: &SegmentParams) -> Result<Vec<usize>> {
    if p.window == 0 {
        return invalid("window", "must be at least 1");
    }
    if p.min_len == 0 {
        return invalid("min_len", "must be at least 1");
    }
    if !p.cutoff.is_finite() {
        return invalid("cutoff", "must be finite");
    }
    if let Some(m) = p.max_len {
        if m < p.min_len {
            return invalid("max_len", "must be at least min_len");
        }
    }
    let n = passages.len();
    if n == 0 {
        return Err(Error::Empty);
    }
    let _span = tracing::info_span!("segment", n, dim = passages.dim()).entered();

    // Kept passages: every row the guards did not exclude (duplicates stay), and with a usable norm.
    let d = passages.dim();
    let mut rows: Vec<usize> = Vec::new();
    let mut inv: Vec<f64> = Vec::new();
    for i in 0..n {
        if passages.kept_index(i).is_none() {
            continue;
        }
        let Some(row) = passages.row(i) else { continue };
        let norm = row.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>().sqrt();
        if norm > 0.0 && norm.is_finite() {
            rows.push(i);
            inv.push(1.0 / norm);
        }
    }
    let m = rows.len();
    if m < 2 {
        return Ok(vec![0]);
    }
    let row_of = |k: usize| passages.row(rows[k]).unwrap_or(&[]);

    // sim[g] for the gap before kept passage g (g = 1..m); sums are updated as the gap moves right.
    let mut sim = try_vec(m, 0f64)?;
    let mut before = try_vec(d, 0f64)?;
    let mut after = try_vec(d, 0f64)?;
    let w = p.window;
    let add = |acc: &mut [f64], k: usize, sign: f64| {
        let s = sign * inv[k];
        for (a, &x) in acc.iter_mut().zip(row_of(k)) {
            *a += s * x as f64;
        }
    };
    add(&mut before, 0, 1.0);
    for k in 1..=w.min(m - 1) {
        add(&mut after, k, 1.0);
    }
    #[allow(clippy::needless_range_loop)]
    for g in 1..m {
        let (mut dot, mut nb, mut na) = (0f64, 0f64, 0f64);
        for (b, a) in before.iter().zip(&after) {
            dot += b * a;
            nb += b * b;
            na += a * a;
        }
        sim[g] = if nb > 0.0 && na > 0.0 { dot / (nb.sqrt() * na.sqrt()) } else { 0.0 };
        if g + 1 < m {
            add(&mut before, g, 1.0);
            if g >= w {
                add(&mut before, g - w, -1.0);
            }
            add(&mut after, g, -1.0);
            if g.saturating_add(w) < m {
                add(&mut after, g + w, 1.0);
            }
        }
    }

    // Depth of each gap against the nearest peak on each side (a peak is where the walk stops rising).
    let mut depth = try_vec(m, 0f64)?;
    for g in 1..m {
        let mut l = g;
        while l > 1 && sim[l - 1] > sim[l] {
            l -= 1;
        }
        let mut r = g;
        while r + 1 < m && sim[r + 1] > sim[r] {
            r += 1;
        }
        depth[g] = (sim[l] - sim[g]) + (sim[r] - sim[g]);
    }
    let gaps = (m - 1) as f64;
    let mean = depth[1..].iter().sum::<f64>() / gaps;
    let var = depth[1..].iter().map(|x| (x - mean) * (x - mean)).sum::<f64>() / gaps;
    let threshold = mean - p.cutoff * var.sqrt();

    // Candidates by depth, deepest first, ties to the earlier gap; keep one when two are too close.
    let mut cand: Vec<usize> = (1..m).filter(|&g| depth[g] > threshold && depth[g] > MIN_DEPTH).collect();
    cand.sort_by(|&a, &b| depth[b].total_cmp(&depth[a]).then(a.cmp(&b)));
    let mut cuts: BTreeSet<usize> = BTreeSet::new();
    for g in cand {
        let near_start = g < p.min_len || m - g < p.min_len;
        let below = cuts.range(..g).next_back().is_some_and(|&c| g - c < p.min_len);
        let above = cuts.range(g..).next().is_some_and(|&c| c - g < p.min_len);
        if !(near_start || below || above) {
            cuts.insert(g);
        }
    }

    // Split what is longer than max_len.
    if let Some(max_len) = p.max_len {
        let mut stack: Vec<(usize, usize)> = Vec::new();
        let mut edges: Vec<usize> = vec![0];
        edges.extend(cuts.iter().copied());
        edges.push(m);
        for e in edges.windows(2) {
            stack.push((e[0], e[1]));
        }
        while let Some((a, b)) = stack.pop() {
            if b - a <= max_len || b - a < p.min_len.saturating_mul(2) {
                continue;
            }
            let mut best = a + p.min_len;
            for g in a + p.min_len..=b - p.min_len {
                if depth[g] > depth[best] {
                    best = g;
                }
            }
            cuts.insert(best);
            stack.push((a, best));
            stack.push((best, b));
        }
    }

    let mut out = Vec::with_capacity(cuts.len() + 1);
    out.push(0);
    out.extend(cuts.iter().map(|&g| rows[g]));
    tracing::info!(passages = m, segments = out.len(), "segment");
    Ok(out)
}
