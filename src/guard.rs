//! Input guards (spec 2.11): bad rows are excluded and reported, exact duplicates are collapsed onto one
//! row with a weight. Nothing here fails a run.

use crate::data::{Metric, Store};
use crate::error::{Result, try_vec};
use rayon::prelude::*;

/// Why a row is not used as itself.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Reason {
    /// A NaN or infinity in the row, or a norm too large for `f32`.
    NonFinite,
    /// Cosine only: norm at most `f32::EPSILON` times the median row norm.
    ZeroNorm,
    /// Cosine only, dimension at least 2: all components equal within `f32::EPSILON` of the largest.
    Constant,
    /// Bytes equal to an earlier kept row; collapsed onto it.
    ExactDuplicate,
    /// Within `dup_eps` of an earlier kept row; collapsed onto it.
    NearDuplicate,
}

/// One count per [`Reason`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ReasonCounts {
    /// Rows with a NaN or infinity.
    pub non_finite: u32,
    /// Rows with (near) zero norm under cosine.
    pub zero_norm: u32,
    /// Constant rows under cosine.
    pub constant: u32,
    /// Rows collapsed as exact duplicates.
    pub exact_duplicate: u32,
    /// Rows collapsed as near duplicates.
    pub near_duplicate: u32,
}

impl ReasonCounts {
    pub(crate) fn add(&mut self, r: Reason) {
        match r {
            Reason::NonFinite => self.non_finite += 1,
            Reason::ZeroNorm => self.zero_norm += 1,
            Reason::Constant => self.constant += 1,
            Reason::ExactDuplicate => self.exact_duplicate += 1,
            Reason::NearDuplicate => self.near_duplicate += 1,
        }
    }
}

/// Why the kept rows cannot give a meaningful result.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Degenerate {
    /// No row survived the guards (or there were no rows).
    NoRows,
    /// Every kept row is the same point.
    SinglePoint,
    /// Fewer distinct kept rows than a topic map needs (`k + 1`, spec 2.11); set by `topic_map`.
    TooFewRows {
        /// Distinct rows needed.
        need: u32,
        /// Distinct rows kept.
        got: u32,
    },
}

/// What the guards did to the input.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct InputReport {
    /// Rows in the input.
    pub rows: u32,
    /// Distinct rows the algorithms run on: rows that are neither excluded nor collapsed.
    pub kept: u32,
    /// One count per reason.
    pub counts: ReasonCounts,
    /// Excluded rows and why, sorted by row.
    pub excluded: Vec<(u32, Reason)>,
    /// Collapsed rows and the row they were collapsed onto, sorted by row.
    pub duplicate_of: Vec<(u32, u32)>,
    /// Set when the kept rows are degenerate.
    pub degenerate: Option<Degenerate>,
}

/// Marker in `node_of_row` for an excluded row.
pub(crate) const NO_NODE: u32 = u32::MAX;

pub(crate) struct Guarded {
    /// Norm of each row (0 for excluded rows).
    pub norms: Vec<f32>,
    /// The kept distinct rows, ascending.
    pub nodes: Vec<u32>,
    /// Weight of each node: 1 plus the rows collapsed onto it.
    pub weights: Vec<u32>,
    /// Node of each row, `NO_NODE` when excluded.
    pub node_of_row: Vec<u32>,
    pub report: InputReport,
}

const NONFINITE: u8 = 1;
const CONSTANT: u8 = 2;

fn row_hash(row: &[f32]) -> u64 {
    let mut h: u64 = 0x243f_6a88_85a3_08d3;
    for x in row {
        h = (h ^ x.to_bits() as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15).rotate_left(29);
    }
    crate::rng::mix(h)
}

fn same_bits(a: &[f32], b: &[f32]) -> bool {
    a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
}

/// Runs every guard in one parallel pass plus a sort for duplicates. `n` fits in `u32`. An int8 store is
/// judged on its de-quantised values (a missing code reads as NaN, so such a row is `NonFinite`).
pub(crate) fn run(store: Store, n: usize, dim: usize, metric: Metric) -> Result<Guarded> {
    let _span = tracing::info_span!("guard", n, dim).entered();
    let start = std::time::Instant::now();
    let mut norms = try_vec(n, 0f32)?;
    let mut flags = try_vec(n, 0u8)?;
    let mut hashes = try_vec(n, 0u64)?;
    const CHUNK: usize = 1024;
    norms
        .par_chunks_mut(CHUNK)
        .zip(flags.par_chunks_mut(CHUNK))
        .zip(hashes.par_chunks_mut(CHUNK))
        .enumerate()
        .for_each(|(c, ((nm, fl), hs))| {
            let mut buf = Vec::new();
            for (r, ((nm, fl), hs)) in nm.iter_mut().zip(fl.iter_mut()).zip(hs.iter_mut()).enumerate() {
                let i = c * CHUNK + r;
                let row = store.row(i, dim, &mut buf);
                let mut finite = true;
                let mut sq = 0f64;
                let (mut lo, mut hi, mut mag) = (f32::INFINITY, f32::NEG_INFINITY, 0f32);
                for &x in row {
                    finite &= x.is_finite();
                    sq += (x as f64) * (x as f64);
                    lo = lo.min(x);
                    hi = hi.max(x);
                    mag = mag.max(x.abs());
                }
                // A squared norm near f32::MAX would overflow the distance arithmetic later.
                if !finite || sq > f32::MAX as f64 / 4.0 {
                    *fl = NONFINITE;
                    continue;
                }
                *nm = sq.sqrt() as f32;
                if hi - lo <= f32::EPSILON * mag {
                    *fl = CONSTANT;
                }
                *hs = row_hash(row);
            }
        });

    let cosine = metric == Metric::Cosine;
    let zero_cut = if cosine {
        let mut finite: Vec<f32> =
            norms.iter().zip(&flags).filter(|&(_, &f)| f & NONFINITE == 0).map(|(&x, _)| x).collect();
        if finite.is_empty() {
            0.0
        } else {
            let mid = finite.len() / 2;
            let (_, m, _) = finite.select_nth_unstable_by(mid, f32::total_cmp);
            f32::EPSILON * *m
        }
    } else {
        0.0
    };

    let mut report = InputReport { rows: n as u32, ..Default::default() };
    let mut excluded = try_vec(n, false)?;
    for i in 0..n {
        let reason = if flags[i] & NONFINITE != 0 {
            Some(Reason::NonFinite)
        } else if cosine && norms[i] <= zero_cut {
            Some(Reason::ZeroNorm)
        } else if cosine && dim >= 2 && flags[i] & CONSTANT != 0 {
            Some(Reason::Constant)
        } else {
            None
        };
        if let Some(r) = reason {
            excluded[i] = true;
            norms[i] = 0.0;
            report.excluded.push((i as u32, r));
            report.counts.add(r);
        }
    }

    // Exact duplicates: sort kept rows by (hash, row); within a run of equal hashes the earliest row with
    // the same bits is the representative.
    let mut keyed: Vec<(u64, u32)> = (0..n).filter(|&i| !excluded[i]).map(|i| (hashes[i], i as u32)).collect();
    drop(hashes);
    keyed.par_sort_unstable();
    let groups: Vec<&[(u64, u32)]> = keyed.chunk_by(|a, b| a.0 == b.0).filter(|g| g.len() > 1).collect();
    let mut dups: Vec<(u32, u32)> = groups
        .par_iter()
        .flat_map_iter(|g| {
            let mut reps: Vec<u32> = Vec::new();
            let mut out = Vec::new();
            let (mut ba, mut bb) = (Vec::new(), Vec::new());
            for &(_, r) in g.iter() {
                let rr = store.row(r as usize, dim, &mut bb);
                match reps.iter().find(|&&p| same_bits(store.row(p as usize, dim, &mut ba), rr)) {
                    Some(&p) => out.push((r, p)),
                    None => reps.push(r),
                }
            }
            out
        })
        .collect();
    drop(keyed);
    dups.par_sort_unstable();

    let mut node_of_row = try_vec(n, NO_NODE)?;
    let mut is_dup = try_vec(n, false)?;
    for &(r, _) in &dups {
        is_dup[r as usize] = true;
    }
    let mut nodes = Vec::new();
    for i in 0..n {
        if !excluded[i] && !is_dup[i] {
            node_of_row[i] = nodes.len() as u32;
            nodes.push(i as u32);
        }
    }
    let mut weights = try_vec(nodes.len(), 1u32)?;
    for &(r, p) in &dups {
        let node = node_of_row[p as usize];
        node_of_row[r as usize] = node;
        weights[node as usize] += 1;
        report.counts.add(Reason::ExactDuplicate);
    }
    report.duplicate_of = dups;
    report.kept = nodes.len() as u32;
    report.degenerate = match nodes.len() {
        0 => Some(Degenerate::NoRows),
        1 => Some(Degenerate::SinglePoint),
        _ => None,
    };
    tracing::info!(
        n,
        dim,
        kept = report.kept,
        excluded = report.excluded.len(),
        duplicates = report.duplicate_of.len(),
        elapsed_ms = start.elapsed().as_millis() as u64,
        "guard"
    );
    Ok(Guarded { norms, nodes, weights, node_of_row, report })
}
