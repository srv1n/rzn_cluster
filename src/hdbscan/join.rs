//! Joining the pieces a kNN graph leaves apart, at their true nearest mutual-reachability distance.
//!
//! Joining them at infinite distance (spec 2.6 as first written) makes every piece a child of the root born
//! at density 0, which inflates its stability by its size times the density at which exact HDBSCAN would
//! have joined it; excess of mass then keeps whole pieces in place of the clusters inside them (measured in
//! `docs/ALGORITHMS.md`, S7). So the pieces are joined as exact HDBSCAN joins them: Boruvka's algorithm over
//! pieces, each round finding every piece's lightest mutual-reachability edge to any other piece with a
//! nearest-neighbour search in a k-d tree that skips subtrees lying wholly in the searching node's piece.
//! The edges are exact; with an exact kNN graph only edges inside a piece can differ from the exact tree.
//!
//! Each round at least halves the pieces. The search is a branch and bound over boxes, efficient in the
//! low dimensions HDBSCAN runs in (a 2-D or 5-D layout); in high dimensions it degrades toward a scan of all
//! pairs per round.

use super::tree::{Edge, UnionFind};
use crate::control::Control;
use crate::data::Metric;
use crate::error::{Error, Result, try_vec};
use rayon::prelude::*;

/// Points per leaf of the k-d tree.
const LEAF: usize = 16;
/// Nodes searched per parallel task (in piece order).
const CHUNK: usize = 1024;
const MIXED: u32 = u32::MAX;

/// A k-d tree over gathered points, rows permuted into leaf order.
struct Tree {
    dim: usize,
    /// `perm[p]` is the node at position p.
    perm: Vec<u32>,
    /// Points in position order.
    x: Vec<f32>,
    core: Vec<f32>,
    /// Per tree node: the positions it covers, its children (0 for a leaf), its bounding box, the smallest
    /// core distance under it.
    start: Vec<u32>,
    end: Vec<u32>,
    left: Vec<u32>,
    right: Vec<u32>,
    lo: Vec<f32>,
    hi: Vec<f32>,
    min_core: Vec<f32>,
}

impl Tree {
    fn build(x: &[f32], dim: usize, core: &[f32]) -> Result<Tree> {
        let n = core.len();
        let mut perm: Vec<u32> = (0..n as u32).collect();
        let mut t = Tree {
            dim,
            perm: Vec::new(),
            x: Vec::new(),
            core: Vec::new(),
            start: Vec::new(),
            end: Vec::new(),
            left: Vec::new(),
            right: Vec::new(),
            lo: Vec::new(),
            hi: Vec::new(),
            min_core: Vec::new(),
        };
        // (tree node, start, end): split each node at the median of its widest axis.
        t.push_node(0, n);
        let mut stack = vec![(0usize, 0usize, n)];
        while let Some((node, s, e)) = stack.pop() {
            let (lo, hi) = bounds(x, dim, &perm[s..e]);
            t.lo[node * dim..(node + 1) * dim].copy_from_slice(&lo);
            t.hi[node * dim..(node + 1) * dim].copy_from_slice(&hi);
            t.min_core[node] = perm[s..e].iter().map(|&i| core[i as usize]).fold(f32::INFINITY, f32::min);
            if e - s <= LEAF {
                continue;
            }
            let axis = (0..dim).max_by(|&a, &b| (hi[a] - lo[a]).total_cmp(&(hi[b] - lo[b]))).unwrap_or(0);
            let mid = s + (e - s) / 2;
            perm[s..e].select_nth_unstable_by(mid - s, |&a, &b| {
                x[a as usize * dim + axis].total_cmp(&x[b as usize * dim + axis]).then(a.cmp(&b))
            });
            let l = t.push_node(s, mid);
            let r = t.push_node(mid, e);
            t.left[node] = l as u32;
            t.right[node] = r as u32;
            stack.push((l, s, mid));
            stack.push((r, mid, e));
        }
        let mut xs = try_vec(n * dim, 0f32)?;
        let mut cs = try_vec(n, 0f32)?;
        for (p, &i) in perm.iter().enumerate() {
            xs[p * dim..(p + 1) * dim].copy_from_slice(&x[i as usize * dim..(i as usize + 1) * dim]);
            cs[p] = core[i as usize];
        }
        t.perm = perm;
        t.x = xs;
        t.core = cs;
        Ok(t)
    }

    fn push_node(&mut self, s: usize, e: usize) -> usize {
        let id = self.start.len();
        self.start.push(s as u32);
        self.end.push(e as u32);
        self.left.push(0);
        self.right.push(0);
        self.lo.extend(std::iter::repeat_n(0.0, self.dim));
        self.hi.extend(std::iter::repeat_n(0.0, self.dim));
        self.min_core.push(f32::INFINITY);
        id
    }

    /// The piece every point under each tree node is in, or `MIXED`. Children follow their parent in
    /// node order, so one reverse pass fills it.
    fn purity(&self, piece_at: &[u32]) -> Vec<u32> {
        let mut pure = vec![MIXED; self.start.len()];
        for node in (0..self.start.len()).rev() {
            pure[node] = if self.left[node] == 0 {
                let ps = &piece_at[self.start[node] as usize..self.end[node] as usize];
                if ps.iter().all(|&p| p == ps[0]) { ps[0] } else { MIXED }
            } else {
                let (a, b) = (pure[self.left[node] as usize], pure[self.right[node] as usize]);
                if a == b { a } else { MIXED }
            };
        }
        pure
    }

    fn box_sq(&self, node: usize, q: &[f32]) -> f32 {
        let (lo, hi) =
            (&self.lo[node * self.dim..(node + 1) * self.dim], &self.hi[node * self.dim..(node + 1) * self.dim]);
        q.iter().zip(lo.iter().zip(hi)).map(|(&v, (&l, &h))| ((l - v).max(0.0).max(v - h)).powi(2)).sum()
    }
}

fn bounds(x: &[f32], dim: usize, ids: &[u32]) -> (Vec<f32>, Vec<f32>) {
    let mut lo = vec![f32::INFINITY; dim];
    let mut hi = vec![f32::NEG_INFINITY; dim];
    for &i in ids {
        for (t, &v) in x[i as usize * dim..(i as usize + 1) * dim].iter().enumerate() {
            lo[t] = lo[t].min(v);
            hi[t] = hi[t].max(v);
        }
    }
    (lo, hi)
}

/// Distance from the squared Euclidean distance of the gathered rows: Euclidean, or 1 - cosine for unit
/// rows (half the squared distance).
fn finish(metric: Metric, sq: f32) -> f32 {
    match metric {
        Metric::Euclidean => sq.sqrt(),
        Metric::Cosine => 0.5 * sq,
    }
}

/// The lighter of two candidate edges by (weight, smaller end, larger end).
fn better(a: Edge, b: Edge) -> Edge {
    let key = |e: Edge| (e.w, e.a.min(e.b), e.a.max(e.b));
    if key(b).0.total_cmp(&key(a).0).then((key(b).1, key(b).2).cmp(&(key(a).1, key(a).2))).is_lt() { b } else { a }
}

const NO_EDGE: Edge = Edge { a: u32::MAX, b: u32::MAX, w: f32::INFINITY };

/// Edges that join the pieces of `forest` over n nodes of `x` (rows of `dim`, as gathered) into one tree:
/// for each round of Boruvka's algorithm, the lightest mutual-reachability edge from each piece to any
/// other. Returns `pieces - 1` edges.
pub(crate) fn join_pieces(
    x: &[f32],
    dim: usize,
    metric: Metric,
    core: &[f32],
    forest: &[Edge],
    c: &Control,
) -> Result<Vec<Edge>> {
    let n = core.len();
    if x.len() != n * dim {
        return Err(Error::LengthMismatch { expected: n * dim, got: x.len() });
    }
    let mut uf = UnionFind::new(n)?;
    for e in forest {
        uf.union(e.a, e.b);
    }
    let tree = Tree::build(x, dim, core)?;
    let mut out = Vec::new();
    loop {
        c.check()?;
        // Pieces numbered by their union-find root; positions in piece order for the chunked search.
        let mut piece = try_vec(n, 0u32)?;
        for (i, p) in piece.iter_mut().enumerate() {
            *p = uf.find(i as u32);
        }
        let piece_at: Vec<u32> = tree.perm.iter().map(|&i| piece[i as usize]).collect();
        let pure = tree.purity(&piece_at);
        if pure[0] != MIXED {
            break;
        }
        let mut order: Vec<u32> = (0..n as u32).collect();
        order.sort_unstable_by_key(|&i| (piece[i as usize], i));
        // Each chunk: the lightest edge out of each piece it covers, searched with that piece's running bound.
        let found: Vec<Vec<(u32, Edge)>> = order
            .par_chunks(CHUNK)
            .map(|chunk| {
                let mut res: Vec<(u32, Edge)> = Vec::new();
                let mut stack = Vec::new();
                for &a in chunk {
                    let pa = piece[a as usize];
                    if res.last().map(|r| r.0) != Some(pa) {
                        res.push((pa, NO_EDGE));
                    }
                    let Some(slot) = res.last_mut() else { continue };
                    let ca = core[a as usize];
                    if ca > slot.1.w {
                        continue;
                    }
                    let q = &x[a as usize * dim..(a as usize + 1) * dim];
                    stack.clear();
                    stack.push(0usize);
                    while let Some(node) = stack.pop() {
                        if pure[node] == pa {
                            continue;
                        }
                        let lb = finish(metric, tree.box_sq(node, q)).max(ca).max(tree.min_core[node]);
                        if lb > slot.1.w {
                            continue;
                        }
                        if tree.left[node] == 0 {
                            for p in tree.start[node] as usize..tree.end[node] as usize {
                                if piece_at[p] == pa {
                                    continue;
                                }
                                let xb = &tree.x[p * dim..(p + 1) * dim];
                                let sq: f32 = q.iter().zip(xb).map(|(u, v)| (u - v) * (u - v)).sum();
                                let w = finish(metric, sq).max(ca).max(tree.core[p]);
                                if w <= slot.1.w {
                                    slot.1 = better(slot.1, Edge { a, b: tree.perm[p], w });
                                }
                            }
                        } else {
                            let (l, r) = (tree.left[node] as usize, tree.right[node] as usize);
                            let (near, far) = if tree.box_sq(l, q) <= tree.box_sq(r, q) { (l, r) } else { (r, l) };
                            stack.push(far);
                            stack.push(near);
                        }
                    }
                }
                res
            })
            .collect();
        // Lightest edge per piece over all chunks, in piece order; then join.
        let mut best: Vec<(u32, Edge)> = found.into_iter().flatten().collect();
        best.sort_by_key(|&(p, _)| p);
        let mut per_piece: Vec<Edge> = Vec::new();
        for group in best.chunk_by(|a, b| a.0 == b.0) {
            per_piece.push(group.iter().fold(NO_EDGE, |acc, &(_, e)| better(acc, e)));
        }
        per_piece
            .sort_by(|a, b| a.w.total_cmp(&b.w).then((a.a.min(a.b), a.a.max(a.b)).cmp(&(b.a.min(b.b), b.a.max(b.b)))));
        let before = out.len();
        for e in per_piece {
            if e.a == u32::MAX {
                continue;
            }
            if uf.find(e.a) != uf.find(e.b) {
                uf.union(e.a, e.b);
                out.push(e);
            }
        }
        if out.len() == before {
            // Every remaining edge is infinite or missing: leave the rest to the join at infinity.
            break;
        }
    }
    Ok(out)
}
