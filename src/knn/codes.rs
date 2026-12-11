//! Compressed codes for the partitioned neighbour search (S20, ruling R18): what the cell search and
//! NN-Descent compare, before the lists are re-ranked on the full vectors.
//!
//! Both codes start from the same orthogonal map of every row: subtract the mean row, then three rounds
//! of (random signs, a random permutation, Walsh-Hadamard transforms on blocks of a power of two). The
//! map keeps distances, spreads each row's energy evenly over its values and turns the coordinate axes
//! into random directions, which is what a sign code and a single per-row scale need.
//!
//! - **1-bit** ([`Bits`], RaBitQ's idea, Gao and Long 2024, in its symmetric form): the sign of every
//!   mapped value, one bit each, and the norm of the centred row. The angle between two centred rows is
//!   estimated from the bits that differ, `pi * h / B` (Charikar 2002), and the distance from the two
//!   norms and that angle. Comparing two rows is a popcount over `B / 64` words. 192 bytes per row (plus
//!   4 for the norm) at 1,536 values.
//! - **int8** ([`Int8`]): the mapped values as signed bytes with one scale per row (the largest magnitude
//!   over 127), and the squared norm of the decoded row. Distances come from `i8 x i8 -> i32` dot
//!   products. One byte per value plus 8 per row. (Decoding gathered blocks into `f32` for the block
//!   kernel instead measured the same on arXiv in S20: 23.2 against 23.3 s.)
//!
//! Distances are in the search's units (squared Euclidean, or 1 - cosine). Every code is a function of the
//! row, the mean row and the seed, computed in fixed chunks, so the codes do not depend on the thread
//! count.

use crate::control::{Control, Stage};
use crate::data::{Metric, Vectors};
use crate::error::{Result, try_vec};
use crate::linalg::{dots, dots_i8, hamming};
use crate::rng::Rng;
use rayon::prelude::*;

/// Rounds of (signs, permutation, block transform) in the map.
const ROUNDS: usize = 3;
/// Nodes per parallel chunk while encoding (and per progress step).
const CHUNK: usize = 4096;
/// Largest block of the Walsh-Hadamard transform.
const MAX_BLOCK: usize = 1024;

/// What the cell search and the descent compare.
pub(super) trait Space: Sync {
    /// One stored value.
    type Elem: Copy + Default + Send + Sync;
    /// Scratch of one thread.
    type Tmp: Default + Send;
    /// Values per gathered row.
    fn width(&self) -> usize;
    /// Copies the rows of nodes `ids` into `out`, `width()` values each.
    fn gather(&self, ids: &[u32], out: &mut Vec<Self::Elem>);
    /// `out[i * bid.len() + j]` = the distance of row `i` of `a` (node `aid[i]`) and row `j` of `b`
    /// (node `bid[j]`), in the search's units.
    fn cross(
        &self,
        a: &[Self::Elem],
        aid: &[u32],
        b: &[Self::Elem],
        bid: &[u32],
        out: &mut Vec<f32>,
        tmp: &mut Self::Tmp,
    ) -> Result<()>;
}

/// The full vectors through the block kernel.
pub(super) struct Full<'a, 'v> {
    pub v: &'a Vectors<'v>,
    pub sq: &'a [f32],
}

impl Space for Full<'_, '_> {
    type Elem = f32;
    type Tmp = ();

    fn width(&self) -> usize {
        self.v.dim()
    }

    fn gather(&self, ids: &[u32], out: &mut Vec<f32>) {
        self.v.gather(ids, out);
    }

    fn cross(&self, a: &[f32], aid: &[u32], b: &[f32], bid: &[u32], out: &mut Vec<f32>, _: &mut ()) -> Result<()> {
        let p = bid.len();
        out.clear();
        out.resize(aid.len() * p, 0.0);
        dots(a, b, self.v.dim(), out)?;
        let cosine = self.v.metric() == Metric::Cosine;
        for (row, &x) in out.chunks_exact_mut(p.max(1)).zip(aid) {
            let sx = self.sq[x as usize];
            for (o, &y) in row.iter_mut().zip(bid) {
                *o = if cosine { (1.0 - *o).max(0.0) } else { (sx + self.sq[y as usize] - 2.0 * *o).max(0.0) };
            }
        }
        Ok(())
    }
}

/// The orthogonal map of the rows: centre, then `ROUNDS` of signs, permutation and block transforms.
pub(super) struct Rotation {
    dim: usize,
    /// Mapped values per row: `dim` rounded up to a multiple of 64.
    padded: usize,
    block: usize,
    centre: Vec<f32>,
    signs: Vec<f32>,
    perm: Vec<u32>,
    /// The transforms' combined scale, `block^(-ROUNDS / 2)`.
    scale: f32,
}

impl Rotation {
    /// The map of the first `width` values of the nodes of `v` (as [`Vectors::gather`] gives them) under
    /// `seed`.
    pub(super) fn new(v: &Vectors, width: usize, seed: u64, c: &Control) -> Result<Rotation> {
        let dim = width.clamp(1, v.dim().max(1));
        let padded = dim.div_ceil(64).max(1) * 64;
        let block = (1usize << padded.trailing_zeros()).min(MAX_BLOCK);
        let centre = mean(v, dim, c)?;
        let mut rng = Rng::stream(seed, Stage::Encode.id(), 0);
        let mut signs = Vec::with_capacity(ROUNDS * padded);
        let mut perm = Vec::with_capacity(ROUNDS * padded);
        for _ in 0..ROUNDS {
            signs.extend((0..padded).map(|_| if rng.next_u64() >> 63 == 0 { 1f32 } else { -1f32 }));
            let mut p: Vec<u32> = (0..padded as u32).collect();
            for i in (1..padded).rev() {
                let j = rng.below(i as u64 + 1) as usize;
                p.swap(i, j);
            }
            perm.extend_from_slice(&p);
        }
        let scale = (block as f64).powf(-(ROUNDS as f64) / 2.0) as f32;
        Ok(Rotation { dim, padded, block, centre, signs, perm, scale })
    }

    /// Mapped values per row.
    pub(super) fn padded(&self) -> usize {
        self.padded
    }

    /// Maps the first `dim` values of one gathered row into `out` (`padded` values); `tmp` is scratch of
    /// the same length.
    pub(super) fn apply(&self, row: &[f32], out: &mut [f32], tmp: &mut [f32]) {
        let p = self.padded;
        for ((o, &x), &m) in out.iter_mut().zip(row).zip(&self.centre) {
            *o = x - m;
        }
        out[self.dim..p].fill(0.0);
        for r in 0..ROUNDS {
            let (signs, perm) = (&self.signs[r * p..(r + 1) * p], &self.perm[r * p..(r + 1) * p]);
            for ((t, &s), &j) in tmp.iter_mut().zip(signs).zip(perm) {
                *t = out[j as usize] * s;
            }
            for b in tmp.chunks_exact_mut(self.block) {
                fwht(b);
            }
            out.copy_from_slice(tmp);
        }
        for o in out.iter_mut() {
            *o *= self.scale;
        }
    }
}

impl Rotation {
    /// The first `sw` mapped values of every node of `v` (a random projection of the centred rows), for
    /// the partition when no codes are made.
    pub(super) fn sketch(&self, v: &Vectors, sw: usize, c: &Control) -> Result<Vec<f32>> {
        let n = v.n_nodes();
        let sw = sw.min(self.padded);
        let mut out = try_vec(n * sw, 0f32)?;
        let tracker = c.tracker(Stage::Encode, n as u64);
        c.check()?;
        out.par_chunks_mut(CHUNK * sw.max(1)).enumerate().try_for_each(|(ch, o)| {
            let lo = ch * CHUNK;
            let hi = (lo + CHUNK).min(n);
            let mut buf = Vec::new();
            v.gather_range(lo, hi, &mut buf);
            let (mut m, mut t) = (vec![0f32; self.padded], vec![0f32; self.padded]);
            for (row, s) in buf.chunks_exact(v.dim()).zip(o.chunks_exact_mut(sw.max(1))) {
                self.apply(row, &mut m, &mut t);
                s.copy_from_slice(&m[..sw]);
            }
            tracker.step((hi - lo) as u64)
        })?;
        tracker.finish();
        Ok(out)
    }
}

/// The unnormalised Walsh-Hadamard transform of a block whose length is a power of two, in place.
fn fwht(a: &mut [f32]) {
    let n = a.len();
    let mut h = 1;
    while h < n {
        for pair in a.chunks_exact_mut(2 * h) {
            let (x, y) = pair.split_at_mut(h);
            for (p, q) in x.iter_mut().zip(y.iter_mut()) {
                let (s, t) = (*p, *q);
                *p = s + t;
                *q = s - t;
            }
        }
        h *= 2;
    }
}

/// The mean of the first `width` values of the gathered node rows, summed in `f64` over fixed chunks and
/// the chunks in order.
fn mean(v: &Vectors, width: usize, c: &Control) -> Result<Vec<f32>> {
    let (n, d) = (v.n_nodes(), v.dim());
    c.check()?;
    let parts: Vec<Vec<f64>> = (0..n.div_ceil(CHUNK))
        .into_par_iter()
        .map(|ch| {
            let mut buf = Vec::new();
            v.gather_range(ch * CHUNK, ((ch + 1) * CHUNK).min(n), &mut buf);
            let mut s = vec![0f64; width];
            for row in buf.chunks_exact(d) {
                for (a, &x) in s.iter_mut().zip(row) {
                    *a += f64::from(x);
                }
            }
            s
        })
        .collect();
    let mut total = vec![0f64; width];
    for p in &parts {
        for (a, &x) in total.iter_mut().zip(p) {
            *a += x;
        }
    }
    let inv = 1.0 / n.max(1) as f64;
    Ok(total.iter().map(|&x| (x * inv) as f32).collect())
}

/// Runs `f(mapped row, the node's `per_node` slots of `out`)` for every node, in parallel over fixed
/// chunks, and stores what it returns in `extra[node]`. With `sw` above 0, also writes the first `sw`
/// mapped values of every node to `sketch` (`sw` per node).
#[allow(clippy::too_many_arguments)]
fn encode<T: Send, F>(
    v: &Vectors,
    rot: &Rotation,
    out: &mut [T],
    per_node: usize,
    extra: &mut [f32],
    sketch: &mut [f32],
    sw: usize,
    c: &Control,
    f: F,
) -> Result<()>
where
    F: Fn(&[f32], &mut [T]) -> f32 + Sync,
{
    let n = v.n_nodes();
    let tracker = c.tracker(Stage::Encode, n as u64);
    c.check()?;
    let chunks = n.div_ceil(CHUNK);
    let mut sk: Vec<&mut [f32]> =
        if sw > 0 { sketch.chunks_mut(CHUNK * sw).collect() } else { (0..chunks).map(|_| &mut [][..]).collect() };
    out.par_chunks_mut(CHUNK * per_node)
        .zip(extra.par_chunks_mut(CHUNK))
        .zip(sk.par_iter_mut())
        .enumerate()
        .try_for_each(|(ch, ((o, e), s))| {
            let lo = ch * CHUNK;
            let hi = (lo + CHUNK).min(n);
            let mut buf = Vec::new();
            v.gather_range(lo, hi, &mut buf);
            let (mut m, mut t) = (vec![0f32; rot.padded], vec![0f32; rot.padded]);
            for (i, ((row, slot), x)) in
                buf.chunks_exact(v.dim()).zip(o.chunks_exact_mut(per_node)).zip(e.iter_mut()).enumerate()
            {
                rot.apply(row, &mut m, &mut t);
                *x = f(&m, slot);
                if sw > 0 {
                    s[i * sw..(i + 1) * sw].copy_from_slice(&m[..sw]);
                }
            }
            tracker.step((hi - lo) as u64)
        })?;
    tracker.finish();
    Ok(())
}

/// 0.5 under cosine (1 - cosine is half the squared distance of unit rows), 1 under Euclidean.
fn half(v: &Vectors) -> f32 {
    if v.metric() == Metric::Cosine { 0.5 } else { 1.0 }
}

/// 1-bit codes: the signs of the mapped rows, and the norms of the centred rows.
pub(super) struct Bits {
    words: usize,
    codes: Vec<u64>,
    norm: Vec<f32>,
    /// cos(pi * h / B) for h = 0..=B.
    cos: Vec<f32>,
    half: f32,
}

impl Bits {
    /// Encodes the nodes of `v`; with `sw` above 0 also returns the first `sw` mapped values of every
    /// node (a random projection of the centred rows, for the partition).
    pub(super) fn new(v: &Vectors, rot: &Rotation, sw: usize, c: &Control) -> Result<(Bits, Vec<f32>)> {
        let n = v.n_nodes();
        let sw = sw.min(rot.padded);
        let mut sketch = try_vec(n * sw, 0f32)?;
        let words = rot.padded / 64;
        let mut codes = try_vec(n * words, 0u64)?;
        let mut norm = try_vec(n, 0f32)?;
        // The map is orthogonal, so the mapped row's norm is the centred row's.
        encode(v, rot, &mut codes, words, &mut norm, &mut sketch, sw, c, |m, out| {
            for (w, vals) in out.iter_mut().zip(m.chunks_exact(64)) {
                let mut x = 0u64;
                for (b, &val) in vals.iter().enumerate() {
                    x |= u64::from(val > 0.0) << b;
                }
                *w = x;
            }
            m.iter().map(|&x| f64::from(x) * f64::from(x)).sum::<f64>().sqrt() as f32
        })?;
        let bits = words * 64;
        let cos = (0..=bits).map(|h| (std::f64::consts::PI * h as f64 / bits as f64).cos() as f32).collect();
        Ok((Bits { words, codes, norm, cos, half: half(v) }, sketch))
    }

    /// Bytes per node.
    pub(super) fn bytes_per_row(&self) -> usize {
        self.words * 8 + 4
    }
}

impl Space for Bits {
    type Elem = u64;
    type Tmp = Vec<u32>;

    fn width(&self) -> usize {
        self.words
    }

    fn gather(&self, ids: &[u32], out: &mut Vec<u64>) {
        out.clear();
        out.reserve(ids.len() * self.words);
        for &i in ids {
            let i = i as usize;
            out.extend_from_slice(&self.codes[i * self.words..(i + 1) * self.words]);
        }
    }

    fn cross(
        &self,
        a: &[u64],
        aid: &[u32],
        b: &[u64],
        bid: &[u32],
        out: &mut Vec<f32>,
        h: &mut Vec<u32>,
    ) -> Result<()> {
        let (w, p) = (self.words, bid.len());
        out.clear();
        out.resize(aid.len() * p, 0.0);
        h.clear();
        h.resize(p, 0);
        for ((row, q), &x) in out.chunks_exact_mut(p.max(1)).zip(a.chunks_exact(w)).zip(aid) {
            hamming(q, b, h);
            let nx = self.norm[x as usize];
            for ((o, &hh), &y) in row.iter_mut().zip(h.iter()).zip(bid) {
                let ny = self.norm[y as usize];
                *o = (self.half * (nx * nx + ny * ny - 2.0 * nx * ny * self.cos[hh as usize])).max(0.0);
            }
        }
        Ok(())
    }
}

/// int8 codes of the mapped rows, one scale per row.
pub(super) struct Int8 {
    width: usize,
    codes: Vec<i8>,
    scale: Vec<f32>,
    /// Squared norm of each decoded row.
    sq: Vec<f32>,
    half: f32,
}

impl Int8 {
    /// Encodes the nodes of `v`, with a sketch as [`Bits::new`].
    pub(super) fn new(v: &Vectors, rot: &Rotation, sw: usize, c: &Control) -> Result<(Int8, Vec<f32>)> {
        let n = v.n_nodes();
        let sw = sw.min(rot.padded);
        let mut sketch = try_vec(n * sw, 0f32)?;
        let width = rot.padded;
        let mut codes = try_vec(n * width, 0i8)?;
        let mut scale = try_vec(n, 0f32)?;
        encode(v, rot, &mut codes, width, &mut scale, &mut sketch, sw, c, |m, out| {
            let top = m.iter().fold(0f32, |a, &x| a.max(x.abs()));
            let s = if top > 0.0 { top / 127.0 } else { 0.0 };
            for (o, &x) in out.iter_mut().zip(m) {
                *o = if s > 0.0 { (x / s).round().clamp(-127.0, 127.0) as i8 } else { 0 };
            }
            s
        })?;
        let mut sq = try_vec(n, 0f32)?;
        sq.par_iter_mut().zip(codes.par_chunks(width)).zip(scale.par_iter()).for_each(|((e, q), &s)| {
            let ss: i64 = q.iter().map(|&x| i64::from(x) * i64::from(x)).sum();
            *e = (s * s) * ss as f32;
        });
        Ok((Int8 { width, codes, scale, sq, half: half(v) }, sketch))
    }

    /// Bytes per node.
    pub(super) fn bytes_per_row(&self) -> usize {
        self.width + 8
    }
}

impl Space for Int8 {
    type Elem = i8;
    type Tmp = Vec<i32>;

    fn width(&self) -> usize {
        self.width
    }

    fn gather(&self, ids: &[u32], out: &mut Vec<i8>) {
        out.clear();
        out.reserve(ids.len() * self.width);
        for &i in ids {
            let i = i as usize;
            out.extend_from_slice(&self.codes[i * self.width..(i + 1) * self.width]);
        }
    }

    fn cross(
        &self,
        a: &[i8],
        aid: &[u32],
        b: &[i8],
        bid: &[u32],
        out: &mut Vec<f32>,
        tmp: &mut Vec<i32>,
    ) -> Result<()> {
        let (w, p) = (self.width, bid.len());
        out.clear();
        out.resize(aid.len() * p, 0.0);
        let d = tmp;
        d.clear();
        d.resize(p, 0);
        for ((row, q), &x) in out.chunks_exact_mut(p.max(1)).zip(a.chunks_exact(w)).zip(aid) {
            dots_i8(q, b, d);
            let (sx, ex) = (self.scale[x as usize], self.sq[x as usize]);
            for ((o, &dd), &y) in row.iter_mut().zip(d.iter()).zip(bid) {
                let y = y as usize;
                *o = (self.half * (ex + self.sq[y] - 2.0 * sx * self.scale[y] * dd as f32)).max(0.0);
            }
        }
        Ok(())
    }
}
