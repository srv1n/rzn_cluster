//! The kNN graph (spec 2.4): exact for small inputs; for large ones, partition with k-means, search each
//! row exactly against its own cell and its own nearest cells for a first list, then improve the lists by
//! NN-Descent's local joins on the block kernel (`knn/descent.rs`; open question 9.1, S19; numbers in
//! `docs/BENCHMARKS.md`). Optional collapse of near duplicates with repair.
//!
//! Graph nodes are the kept rows of the input (see [`Vectors::kept`]), minus any rows collapsed as near
//! duplicates. Neighbour ids are node indices; [`KnnGraph::row`] maps a node back to its input row.

use crate::control::{Control, Stage};
use crate::data::{Metric, Vectors};
use crate::error::{Error, Result, invalid, try_vec};
use crate::guard::NO_NODE;
use crate::kmeans::{self, Init};
use crate::linalg::{BLOCK, dots, push_top};

mod descent;
mod join;
use crate::rng::Rng;
use rayon::prelude::*;

/// Rows of a candidate cell gathered at once.
const CAND_BLOCK: usize = 4096;
/// Cells per batch of parallel cell searches (bounds memory held for results).
const CELL_BATCH: usize = 256;
/// Partition k-means: rows sampled per cell, and rounds.
const SAMPLE_PER_CELL: usize = 64;
const PARTITION_ROUNDS: usize = 10;
/// A cell larger than this many times the mean cell size is split with 2-means.
const SPLIT_FACTOR: usize = 4;
/// The descent stops when a round changes fewer than this share of the list entries (pynndescent's 0.001).
const DESCENT_DELTA: f64 = 0.001;
/// Empty slot in a neighbour list.
const NONE: u32 = u32::MAX;

/// How the graph is built.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KnnMethod {
    /// Exact up to `exact_below` kept rows, partitioned above.
    Auto,
    /// All rows against all rows.
    Exact,
    /// Cells from k-means; each row searched against its own cell and its `probes` nearest other cells
    /// (by centroid distance, chosen per row) for a list of `pool` neighbours, then up to `refine` rounds
    /// of NN-Descent's local join on those lists; the nearest `k` are kept.
    Partitioned,
}

/// kNN graph parameters.
#[derive(Debug, Clone, PartialEq)]
pub struct KnnParams {
    /// Neighbours per row.
    pub k: usize,
    /// Exact or partitioned.
    pub method: KnnMethod,
    /// With [`KnnMethod::Auto`], the largest number of kept rows searched exactly.
    pub exact_below: usize,
    /// Number of cells; `None` means `cell_factor` times the square root of the kept rows.
    pub cells: Option<usize>,
    /// Cells per square root of the kept rows when `cells` is `None`.
    pub cell_factor: f32,
    /// Nearest other cells searched for each row, besides its own, for the lists the descent starts from.
    /// Default 2 (S19, `docs/BENCHMARKS.md`): the descent, not the cell search, brings recall toward the
    /// 0.99 that eval E2 (`docs/SCALE.md`, section 4) found the clusters need (see `pool`). With `refine` 0 the cell
    /// search alone gives the graph, and S15's 16 probes reached 0.991 on E2's set.
    pub probes: usize,
    /// Rows within this distance of an earlier kept row are collapsed onto it (0 turns this off).
    pub dup_eps: f32,
    /// Most rounds of NN-Descent after a partitioned search (spec 2.4, open question 9.1; S19): each
    /// round compares the neighbours and reverse neighbours of every node with one another. The descent
    /// stops earlier when a round changes fewer than 0.1% of the list entries. 0 keeps the cell search's
    /// lists as they are.
    pub refine: usize,
    /// Neighbours kept per node while a partitioned graph is built (at least `k`); the nearest `k` of
    /// them are returned. Recall, time and memory rise with it: the descent's time a little slower than
    /// its square, its working memory by about 19 to 20 bytes per row and entry. Default 64, the largest
    /// pool whose working memory meets spec 5.3 at 1M rows (S19, `docs/BENCHMARKS.md`: 1.19 GB on DBpedia
    /// against the 1.2 GB target). It reaches eval E2's 0.99 recall on 200,000 arXiv rows (0.996) but not
    /// on 1M DBpedia rows (0.984; 0.99 there needs 80, at 1.57 GB).
    pub pool: usize,
}

impl Default for KnnParams {
    fn default() -> Self {
        KnnParams {
            k: 15,
            method: KnnMethod::Auto,
            exact_below: 30_000,
            cells: None,
            cell_factor: 1.0,
            probes: 2,
            dup_eps: 0.0,
            refine: 10,
            pool: 64,
        }
    }
}

/// n nodes by k neighbours, each list sorted by (distance, id).
#[derive(Debug, Clone, PartialEq)]
pub struct KnnGraph {
    k: usize,
    rows: Vec<u32>,
    weights: Vec<u32>,
    node_of_row: Vec<u32>,
    ids: Vec<u32>,
    dist: Vec<f32>,
    cells: Option<Vec<u32>>,
    centroids: Option<Vec<f32>>,
    near_duplicate_of: Vec<(u32, u32)>,
    zero_distance: u64,
}

impl KnnGraph {
    /// Number of nodes.
    pub fn len(&self) -> usize {
        self.rows.len()
    }

    /// True when the graph has no nodes.
    pub fn is_empty(&self) -> bool {
        self.rows.is_empty()
    }

    /// Neighbours per node (lists may be shorter when built from parts).
    pub fn k(&self) -> usize {
        self.k
    }

    /// Neighbour node ids of node `i`, nearest first; empty past the end.
    pub fn neighbors(&self, i: usize) -> &[u32] {
        let Some(list) = self.ids.get(i * self.k..(i + 1) * self.k) else { return &[] };
        let len = list.iter().position(|&x| x == NONE).unwrap_or(self.k);
        &list[..len]
    }

    /// Distances matching [`KnnGraph::neighbors`].
    pub fn distances(&self, i: usize) -> &[f32] {
        let len = self.neighbors(i).len();
        self.dist.get(i * self.k..i * self.k + len).unwrap_or(&[])
    }

    /// The input row node `i` stands for.
    pub fn row(&self, i: usize) -> Option<u32> {
        self.rows.get(i).copied()
    }

    /// Weight of node `i`: the input rows it stands for.
    pub fn weight(&self, i: usize) -> Option<u32> {
        self.weights.get(i).copied()
    }

    /// The node that stands for input row `i`, `None` for excluded rows.
    pub fn node_of_row(&self, i: usize) -> Option<usize> {
        match self.node_of_row.get(i) {
            Some(&n) if n != NO_NODE => Some(n as usize),
            _ => None,
        }
    }

    /// Cell of each node when the graph was partitioned.
    pub fn cells(&self) -> Option<&[u32]> {
        self.cells.as_deref()
    }

    /// Centroid of each cell (row-major, the input dimension, normalised rows under cosine) when the
    /// graph was partitioned. Placing new rows (`place`) searches the cells nearest to each new row.
    pub(crate) fn cell_centroids(&self) -> Option<&[f32]> {
        self.centroids.as_deref()
    }

    /// Rows collapsed as near duplicates, with the row they were collapsed onto; sorted by row.
    pub fn near_duplicates(&self) -> &[(u32, u32)] {
        &self.near_duplicate_of
    }

    /// Neighbour entries at distance 0 after rounding to `f32` precision (at most `f32::EPSILON` times the
    /// row's norm under Euclidean, at most `f32::EPSILON` under cosine): the size of the near-duplicate
    /// problem left in the graph.
    pub fn zero_distance_pairs(&self) -> u64 {
        self.zero_distance
    }

    /// A graph from neighbours the caller already has, one list of `k` entries per input row of `v`:
    /// input row ids (`u32::MAX` for an empty slot) and distances. Lists are read for each kept row;
    /// neighbours that are excluded rows or the row itself are dropped, collapsed duplicates count as their
    /// representative, and each list is sorted by (distance, id).
    ///
    /// ```
    /// use rzn_cluster::{KnnGraph, Metric, Vectors};
    /// let v = Vectors::new(&[0.0f32, 0.0, 1.0, 0.0, 5.0, 5.0], 2, Metric::Euclidean).unwrap();
    /// // Row 0's neighbours are rows 1 and 2, and so on (k = 2).
    /// let ids = [1u32, 2, 0, 2, 1, 0];
    /// let dist = [1.0f32, 50.0, 1.0, 41.0, 41.0, 50.0];
    /// let g = KnnGraph::from_parts(&v, 2, &ids, &dist).unwrap();
    /// assert_eq!(g.k(), 2);
    /// assert_eq!(g.len(), 3);
    /// ```
    pub fn from_parts(v: &Vectors, k: usize, ids: &[u32], distances: &[f32]) -> Result<KnnGraph> {
        if k == 0 {
            return invalid("k", "must be at least 1");
        }
        let n = v.len();
        let want = n.checked_mul(k).ok_or(Error::TooLarge { what: "graph", limit: usize::MAX, got: n })?;
        if ids.len() != want {
            return Err(Error::LengthMismatch { expected: want, got: ids.len() });
        }
        if distances.len() != want {
            return Err(Error::LengthMismatch { expected: want, got: distances.len() });
        }
        let m = v.n_nodes();
        let mut out_ids = try_vec(m * k, NONE)?;
        let mut out_d = try_vec(m * k, f32::INFINITY)?;
        for (node, &row) in v.kept().iter().enumerate() {
            let row = row as usize;
            let (oi, od) = (&mut out_ids[node * k..(node + 1) * k], &mut out_d[node * k..(node + 1) * k]);
            for (&j, &dd) in ids[row * k..(row + 1) * k].iter().zip(&distances[row * k..(row + 1) * k]) {
                if j == NONE {
                    continue;
                }
                if j as usize >= n {
                    return invalid("ids", format!("row id {j} is not below {n}"));
                }
                if !(dd.is_finite() && dd >= 0.0) {
                    return invalid("distances", format!("distance {dd} is not finite and non-negative"));
                }
                let jn = v.node_of_row()[j as usize];
                if jn == NO_NODE || jn as usize == node || oi.contains(&jn) {
                    continue;
                }
                push_top(oi, od, jn, dd);
            }
        }
        Ok(KnnGraph {
            k,
            rows: v.kept().to_vec(),
            weights: v.weights().to_vec(),
            node_of_row: v.node_of_row().to_vec(),
            ids: out_ids,
            dist: out_d,
            cells: None,
            centroids: None,
            near_duplicate_of: Vec::new(),
            zero_distance: 0,
        })
    }
}

/// Builds the kNN graph of the kept rows of `v`.
///
/// ```
/// use rzn_cluster::{knn_graph, Control, KnnParams, Metric, Vectors};
/// let data = [0.0, 0.0, 1.0, 0.0, 0.0, 2.0, 5.0, 5.0];
/// let v = Vectors::new(&data, 2, Metric::Euclidean).unwrap();
/// let g = knn_graph(&v, &KnnParams { k: 2, ..Default::default() }, &Control::default()).unwrap();
/// assert_eq!(g.neighbors(0), &[1, 2]);
/// assert_eq!(g.distances(0), &[1.0, 2.0]);
/// ```
pub fn knn_graph(v: &Vectors, p: &KnnParams, c: &Control) -> Result<KnnGraph> {
    if p.k == 0 {
        return invalid("k", "must be at least 1");
    }
    if p.cells == Some(0) {
        return invalid("cells", "must be at least 1");
    }
    if !(p.cell_factor > 0.0 && p.cell_factor.is_finite()) {
        return invalid("cell_factor", "must be finite and above 0");
    }
    if !(p.dup_eps >= 0.0 && p.dup_eps.is_finite()) {
        return invalid("dup_eps", "must be finite and at least 0");
    }
    let n = v.n_nodes();
    if n < p.k.saturating_add(1) {
        return Err(Error::TooFewPoints { need: p.k.saturating_add(1), got: n });
    }
    let partitioned = match p.method {
        KnnMethod::Exact => false,
        KnnMethod::Partitioned => true,
        KnnMethod::Auto => n > p.exact_below,
    };
    let _span = tracing::info_span!("knn", n, d = v.dim(), k = p.k, partitioned).entered();
    let start = std::time::Instant::now();
    let sq = v.node_sq_norms()?;
    // The descent's longer lists, kept when near duplicates are collapsed: they refill the lists that lose
    // an entry.
    let mut pool_lists: Option<(Vec<u32>, usize)> = None;
    let (mut ids, mut dist, cells) = if partitioned {
        let n_cells = p.cells.unwrap_or(((n as f64).sqrt() * p.cell_factor as f64).round() as usize).clamp(1, n);
        let mut cells = Cells::build(v, n_cells, p.probes, c)?;
        let (ids, dist) = if p.refine == 0 {
            cells.search(v, &sq, p.probes, None, p.k, true, c)?
        } else {
            // Lists of `pool` entries from the cell search, improved by NN-Descent, then cut to k.
            let pool = p.pool.max(p.k).min(n - 1);
            let (mut ids, mut dist) = cells.search(v, &sq, p.probes, None, pool, false, c)?;
            // Each row's probe cells served the search; a repair search finds its own.
            cells.near = None;
            let dp = descent::DescentParams { rounds: p.refine, sample: pool, delta: DESCENT_DELTA };
            descent::descent(v, &sq, &mut ids, &mut dist, pool, dp, &cells.members, c)?;
            let mut oi = try_vec(n * p.k, NONE)?;
            let mut od = try_vec(n * p.k, f32::INFINITY)?;
            oi.par_chunks_mut(p.k).zip(od.par_chunks_mut(p.k)).enumerate().for_each(|(u, (ri, rd))| {
                ri.copy_from_slice(&ids[u * pool..u * pool + p.k]);
                rd.copy_from_slice(&dist[u * pool..u * pool + p.k]);
                polish(v, u, ri, rd);
            });
            if p.dup_eps > 0.0 {
                pool_lists = Some((ids, pool));
            }
            (oi, od)
        };
        let probes = p.probes;
        (ids, dist, Some((cells, probes)))
    } else {
        let all: Vec<u32> = (0..n as u32).collect();
        let (ids, dist) = exact(v, &sq, &all, None, p.k, c)?;
        (ids, dist, None)
    };
    let mut g = KnnGraph {
        k: p.k,
        rows: v.kept().to_vec(),
        weights: v.weights().to_vec(),
        node_of_row: v.node_of_row().to_vec(),
        ids: Vec::new(),
        dist: Vec::new(),
        cells: cells.as_ref().map(|(cl, _)| cl.cell_of.clone()),
        centroids: cells.as_ref().map(|(cl, _)| cl.centroids.clone()),
        near_duplicate_of: Vec::new(),
        zero_distance: 0,
    };
    if p.dup_eps > 0.0 {
        collapse(v, &mut g, &sq, &mut ids, &mut dist, p, cells.as_ref(), pool_lists.as_ref(), c)?;
    } else {
        finish_distances(v.metric(), &mut dist);
        g.ids = ids;
        g.dist = dist;
    }
    g.zero_distance = count_zero(v, &g);
    tracing::info!(n, k = p.k, partitioned, elapsed_ms = start.elapsed().as_millis() as u64, "knn");
    Ok(g)
}

fn count_zero(v: &Vectors, g: &KnnGraph) -> u64 {
    let cosine = v.metric() == Metric::Cosine;
    (0..g.len())
        .into_par_iter()
        .map_init(Vec::new, |buf, i| {
            let scale = if cosine {
                1.0
            } else {
                let row = v.row_values(g.rows[i] as usize, buf);
                row.iter().map(|x| x * x).sum::<f32>().sqrt()
            };
            g.distances(i).iter().filter(|&&d| d <= f32::EPSILON * scale).count() as u64
        })
        .sum()
}

/// Turns the squared distances used while searching into distances.
fn finish_distances(metric: Metric, dist: &mut [f32]) {
    if metric == Metric::Euclidean {
        dist.par_iter_mut().for_each(|d| {
            if d.is_finite() {
                *d = d.sqrt();
            }
        });
    }
}

/// Top-k of each of `queries` among the candidate lists, skipping the query itself and, when `keep` is
/// given, candidates it marks false. Distances are squared Euclidean or 1 - cosine.
fn search(
    v: &Vectors,
    sq: &[f32],
    queries: &[u32],
    cands: &[&[u32]],
    keep: Option<&[bool]>,
    k: usize,
) -> Result<(Vec<u32>, Vec<f32>)> {
    let d = v.dim();
    let cosine = v.metric() == Metric::Cosine;
    let mut q = Vec::new();
    v.gather(queries, &mut q);
    let mut ids = vec![NONE; queries.len() * k];
    let mut dist = vec![f32::INFINITY; queries.len() * k];
    let (mut cbuf, mut out) = (Vec::new(), Vec::new());
    for list in cands {
        let filtered: Vec<u32>;
        let list: &[u32] = match keep {
            Some(keep) => {
                filtered = list.iter().copied().filter(|&j| keep[j as usize]).collect();
                &filtered
            }
            None => list,
        };
        for chunk in list.chunks(CAND_BLOCK) {
            v.gather(chunk, &mut cbuf);
            let p = chunk.len();
            for (qb, qrows) in q.chunks(BLOCK * d).enumerate() {
                let m = qrows.len() / d;
                out.clear();
                out.resize(m * p, 0.0);
                dots(qrows, &cbuf, d, &mut out)?;
                for r in 0..m {
                    let qi = qb * BLOCK + r;
                    let qid = queries[qi];
                    let qs = sq[qid as usize];
                    let (ri, rd) = (&mut ids[qi * k..(qi + 1) * k], &mut dist[qi * k..(qi + 1) * k]);
                    for (&dot, &cid) in out[r * p..(r + 1) * p].iter().zip(chunk) {
                        if cid == qid {
                            continue;
                        }
                        let e =
                            if cosine { (1.0 - dot).max(0.0) } else { (qs + sq[cid as usize] - 2.0 * dot).max(0.0) };
                        if e <= rd[k - 1] {
                            push_top(ri, rd, cid, e);
                        }
                    }
                }
            }
        }
    }
    refine(v, queries, &mut ids, &mut dist, k);
    Ok((ids, dist))
}

/// Recomputes each found distance from the difference of the two rows ([`node_dist`]), then re-sorts each
/// list by (distance, id).
///
/// The search ranks candidates by |x|^2 + |y|^2 - 2 x.y (or 1 - x.y), which loses the low digits of
/// small distances to cancellation; near duplicates and distance-0 counts need them.
fn refine(v: &Vectors, queries: &[u32], ids: &mut [u32], dist: &mut [f32], k: usize) {
    for ((ri, rd), &q) in ids.chunks_exact_mut(k).zip(dist.chunks_exact_mut(k)).zip(queries) {
        polish(v, q as usize, ri, rd);
    }
}

/// [`refine`] for one list: the exact distance of `query` to each id, then sorted by (distance, id).
fn polish(v: &Vectors, query: usize, ids: &mut [u32], dist: &mut [f32]) {
    let mut pairs: [(f32, u32); 64] = [(f32::INFINITY, NONE); 64];
    let mut heap: Vec<(f32, u32)> = Vec::new();
    let found = ids.iter().take_while(|&&c| c != NONE).count();
    let list: &mut [(f32, u32)] = if found <= pairs.len() {
        &mut pairs[..found]
    } else {
        heap.resize(found, (f32::INFINITY, NONE));
        &mut heap
    };
    // Scratch for an int8 working copy (no allocation for f32 rows).
    let mut bufs = (Vec::new(), Vec::new());
    for (slot, &cid) in list.iter_mut().zip(ids.iter()) {
        *slot = (node_dist(v, query, cid as usize, &mut bufs), cid);
    }
    list.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
    for (t, &(e, cid)) in list.iter().enumerate() {
        ids[t] = cid;
        dist[t] = e;
    }
}

/// Squared distance of two kept nodes as the search measures it: squared Euclidean, or 1 - cosine
/// computed as half the squared distance of the unit rows (the same formula as [`refine`]).
/// `bufs` are scratch for an int8 working copy.
fn node_dist(v: &Vectors, a: usize, b: usize, bufs: &mut (Vec<f32>, Vec<f32>)) -> f32 {
    let (ra, sa) = v.node_row(a, &mut bufs.0);
    let (rb, sb) = v.node_row(b, &mut bufs.1);
    let half = if v.metric() == Metric::Cosine { 0.5 } else { 1.0 };
    let mut acc = [0f32; 8];
    let (ca, cb) = (ra.chunks_exact(8), rb.chunks_exact(8));
    let (ta, tb) = (ca.remainder(), cb.remainder());
    for (x, y) in ca.zip(cb) {
        for t in 0..8 {
            let e = x[t] * sa - y[t] * sb;
            acc[t] += e * e;
        }
    }
    let mut sum: f32 = acc.iter().sum();
    for (x, y) in ta.iter().zip(tb) {
        let e = x * sa - y * sb;
        sum += e * e;
    }
    sum * half
}

/// Exact search of `queries` against all nodes, in parallel over 1,024-row blocks of queries.
fn exact(
    v: &Vectors,
    sq: &[f32],
    queries: &[u32],
    keep: Option<&[bool]>,
    k: usize,
    c: &Control,
) -> Result<(Vec<u32>, Vec<f32>)> {
    let all: Vec<u32> = (0..v.n_nodes() as u32).collect();
    // A search restricted by `keep` is the near-duplicate repair, a stage of its own.
    let stage = if keep.is_some() { Stage::Repair } else { Stage::Neighbors };
    let tracker = c.tracker(stage, queries.len() as u64);
    c.check()?;
    let parts: Vec<(Vec<u32>, Vec<f32>)> = queries
        .par_chunks(BLOCK)
        .map(|blk| {
            let r = search(v, sq, blk, &[&all], keep, k)?;
            tracker.step(blk.len() as u64)?;
            Ok(r)
        })
        .collect::<Result<_>>()?;
    tracker.finish();
    let mut ids = Vec::with_capacity(queries.len() * k);
    let mut dist = Vec::with_capacity(queries.len() * k);
    for (i, d) in parts {
        ids.extend_from_slice(&i);
        dist.extend_from_slice(&d);
    }
    Ok((ids, dist))
}

/// Partitions the kept rows of `v` into about `n_cells` cells as the partitioned graph does: the cell of
/// each kept row and the cell centroids. For models whose graph was not partitioned (`place`).
pub(crate) fn partition(v: &Vectors, n_cells: usize, c: &Control) -> Result<(Vec<u32>, Vec<f32>)> {
    let cells = Cells::build(v, n_cells.clamp(1, v.n_nodes().max(1)), 0, c)?;
    Ok((cells.cell_of, cells.centroids))
}

/// A partition of the nodes into cells.
struct Cells {
    /// Cell of each node.
    cell_of: Vec<u32>,
    /// Members of cell c are `members[offsets[c]..offsets[c + 1]]`, ascending.
    offsets: Vec<usize>,
    members: Vec<u32>,
    /// Centroid of each cell, in the gathered space.
    centroids: Vec<f32>,
    /// Each node's `probes` nearest cells other than its own, by centroid, when the assignment found them.
    near: Option<(usize, Vec<u32>)>,
}

/// The `t` nearest centroids of every node, nearest first (ties to the lower centroid), by the distances
/// [`kmeans::assign`] uses: one pass of the kernel over the nodes against the centroids.
fn nearest_cells(v: &Vectors, centroids: &[f32], t: usize, c: &Control) -> Result<Vec<u32>> {
    let d = v.dim();
    let n = v.n_nodes();
    let c_sq: Vec<f32> = centroids.chunks_exact(d).map(|r| r.iter().map(|x| x * x).sum()).collect();
    let mut out = try_vec(n * t, NONE)?;
    out.par_chunks_mut(BLOCK * t).enumerate().try_for_each(|(b, o)| -> Result<()> {
        c.check()?;
        let lo = b * BLOCK;
        let blk: Vec<u32> = (lo as u32..(lo + o.len() / t) as u32).collect();
        let (mut x, mut dd) = (Vec::new(), Vec::new());
        let mut best = vec![f32::INFINITY; o.len()];
        v.gather(&blk, &mut x);
        for (cb, cents) in centroids.chunks(BLOCK * d).enumerate() {
            let p = cents.len() / d;
            dd.clear();
            dd.resize(blk.len() * p, 0.0);
            dots(&x, cents, d, &mut dd)?;
            for (r, &node) in blk.iter().enumerate() {
                let xs = v.node_sq_norm(node as usize);
                let (oi, od) = (&mut o[r * t..(r + 1) * t], &mut best[r * t..(r + 1) * t]);
                for (j, &dot) in dd[r * p..(r + 1) * p].iter().enumerate() {
                    let jj = cb * BLOCK + j;
                    push_top(oi, od, jj as u32, (xs + c_sq[jj] - 2.0 * dot).max(0.0));
                }
            }
        }
        Ok(())
    })?;
    Ok(out)
}

impl Cells {
    fn len(&self) -> usize {
        self.offsets.len() - 1
    }

    fn members(&self, cell: usize) -> &[u32] {
        &self.members[self.offsets[cell]..self.offsets[cell + 1]]
    }

    /// K-means on a seeded sample, assignment of every node, then 2-means splits of any cell over
    /// `SPLIT_FACTOR` times the mean size, so a dense blob cannot make a cell's join quadratic.
    fn build(v: &Vectors, n_cells: usize, probes: usize, c: &Control) -> Result<Cells> {
        let n = v.n_nodes();
        let d = v.dim();
        let tracker = c.tracker(Stage::Partition, PARTITION_ROUNDS as u64 + 2);
        let mut rng = Rng::stream(c.seed, Stage::Partition.id(), 0);
        let sample_n = n.min(n_cells.saturating_mul(SAMPLE_PER_CELL));
        let sample: Vec<u32> = if sample_n == n {
            (0..n as u32).collect()
        } else {
            // Partial Fisher-Yates over node ids.
            let mut pool: Vec<u32> = (0..n as u32).collect();
            for i in 0..sample_n {
                let j = i + rng.below((n - i) as u64) as usize;
                pool.swap(i, j);
            }
            pool.truncate(sample_n);
            pool.sort_unstable();
            pool
        };
        let run = kmeans::fit_ids(v, &sample, n_cells, PARTITION_ROUNDS, 0.0, Init::Random, 0, c, &|| tracker.step(1))?;
        let mut centroids = run.centroids;
        let all: Vec<u32> = (0..n as u32).collect();
        let w: Vec<f64> = v.weights().iter().map(|&x| x as f64).collect();
        // With probes, each node's nearest cells come from the same kernel pass as its own cell.
        let probes = probes.min(n_cells.saturating_sub(1));
        let (mut cell_of, nearest) = if probes > 0 {
            let t = probes + 1;
            let near = nearest_cells(v, &centroids, t, c)?;
            (near.chunks_exact(t).map(|r| r[0]).collect::<Vec<u32>>(), Some((t, near)))
        } else {
            let (l, _, _) = kmeans::assign(v, &all, &w, &centroids, c)?;
            (l, None)
        };
        tracker.step(1)?;

        // Split oversized cells until none is over the cap.
        let cap = (SPLIT_FACTOR * n.div_ceil(n_cells)).max(2 * BLOCK.min(n));
        let mut sizes = vec![0usize; n_cells];
        for &l in &cell_of {
            sizes[l as usize] += 1;
        }
        let mut queue: Vec<u32> = (0..n_cells as u32).filter(|&l| sizes[l as usize] > cap).collect();
        let mut split_round = 1u64;
        while let Some(cell) = queue.pop() {
            let members: Vec<u32> = (0..n as u32).filter(|&i| cell_of[i as usize] == cell).collect();
            if members.len() <= cap {
                continue;
            }
            let two = kmeans::fit_ids(v, &members, 2, PARTITION_ROUNDS, 0.0, Init::Random, split_round, c, &|| Ok(()))?;
            split_round += 1;
            let ones = two.labels.iter().filter(|&&l| l == 1).count();
            let new_id = centroids.len() / d;
            let goes_new: Vec<bool> = if ones == 0 || ones == members.len() {
                // 2-means could not separate them: split by row order.
                (0..members.len()).map(|i| i >= members.len() / 2).collect()
            } else {
                two.labels.iter().map(|&l| l == 1).collect()
            };
            if ones == 0 || ones == members.len() {
                let own = centroids[cell as usize * d..(cell as usize + 1) * d].to_vec();
                centroids.extend_from_slice(&own);
            } else {
                centroids[cell as usize * d..(cell as usize + 1) * d].copy_from_slice(&two.centroids[..d]);
                centroids.extend_from_slice(&two.centroids[d..2 * d]);
            }
            let mut moved = 0;
            for (i, &m) in members.iter().enumerate() {
                if goes_new[i] {
                    cell_of[m as usize] = new_id as u32;
                    moved += 1;
                }
            }
            if members.len() - moved > cap {
                queue.push(cell);
            }
            if moved > cap {
                queue.push(new_id as u32);
            }
            c.check()?;
        }

        // Drop empty cells and build member lists.
        let total = centroids.len() / d;
        let mut count = vec![0usize; total];
        for &l in &cell_of {
            count[l as usize] += 1;
        }
        let mut remap = vec![u32::MAX; total];
        let mut kept_centroids = Vec::new();
        let mut next = 0u32;
        for (cell, &cnt) in count.iter().enumerate() {
            if cnt > 0 {
                remap[cell] = next;
                next += 1;
                kept_centroids.extend_from_slice(&centroids[cell * d..(cell + 1) * d]);
            }
        }
        for l in cell_of.iter_mut() {
            *l = remap[*l as usize];
        }
        let cells = next as usize;
        // Nearest cells stand only when no cell was split or dropped (the centroids are unchanged).
        let near = match nearest {
            Some((t, near)) if split_round == 1 && cells == n_cells => {
                let mut out = try_vec(n * (t - 1), NONE)?;
                for (o, r) in out.chunks_exact_mut(t - 1).zip(near.chunks_exact(t)) {
                    o.copy_from_slice(&r[1..]);
                }
                Some((t - 1, out))
            }
            _ => None,
        };
        let mut offsets = vec![0usize; cells + 1];
        for &l in &cell_of {
            offsets[l as usize + 1] += 1;
        }
        for i in 0..cells {
            offsets[i + 1] += offsets[i];
        }
        let mut fill = offsets.clone();
        let mut members = try_vec(n, 0u32)?;
        for (i, &l) in cell_of.iter().enumerate() {
            members[fill[l as usize]] = i as u32;
            fill[l as usize] += 1;
        }
        tracker.finish();
        tracing::debug!(cells, splits = split_round - 1, "partition");

        Ok(Cells { cell_of, offsets, members, centroids: kept_centroids, near })
    }
}

/// Collapses nodes within `dup_eps` of an earlier kept node onto it, searches again the lists that lost
/// an entry (against kept nodes only), and compacts the graph. With the descent's `pool` lists, a list
/// that lost an entry is refilled from its own pool's kept nodes; it is searched again only when they
/// are too few.
#[allow(clippy::too_many_arguments)]
fn collapse(
    v: &Vectors,
    g: &mut KnnGraph,
    sq: &[f32],
    ids: &mut [u32],
    dist: &mut [f32],
    p: &KnnParams,
    cells: Option<&(Cells, usize)>,
    pool: Option<&(Vec<u32>, usize)>,
    c: &Control,
) -> Result<()> {
    let n = v.n_nodes();
    let k = p.k;
    // Searched distances are squared under Euclidean.
    let eps = if v.metric() == Metric::Euclidean { p.dup_eps * p.dup_eps } else { p.dup_eps };
    let mut rep: Vec<u32> = (0..n as u32).collect();
    for i in 0..n {
        for (&j, &dd) in ids[i * k..(i + 1) * k].iter().zip(&dist[i * k..(i + 1) * k]) {
            if j == NONE || dd > eps {
                break;
            }
            if (j as usize) < i && rep[j as usize] == j {
                rep[i] = j;
                break;
            }
        }
    }
    let keep: Vec<bool> = (0..n).map(|i| rep[i] as usize == i).collect();
    let kept_count = keep.iter().filter(|&&x| x).count();
    if kept_count < k + 1 {
        return Err(Error::TooFewPoints { need: k + 1, got: kept_count });
    }
    let mut affected: Vec<u32> = (0..n as u32)
        .filter(|&i| {
            keep[i as usize]
                && ids[i as usize * k..(i as usize + 1) * k].iter().any(|&j| j != NONE && !keep[j as usize])
        })
        .collect();
    if let Some((pl, width)) = pool {
        let want = k.min(kept_count - 1);
        let mut short = Vec::new();
        for &i in &affected {
            let i = i as usize;
            let (li, ld) = (&mut ids[i * k..(i + 1) * k], &mut dist[i * k..(i + 1) * k]);
            li.fill(NONE);
            ld.fill(f32::INFINITY);
            let from = pl[i * width..(i + 1) * width].iter().copied().filter(|&j| j != NONE && keep[j as usize]);
            let mut got = 0;
            for (slot, j) in li.iter_mut().zip(from) {
                *slot = j;
                got += 1;
            }
            if got < want {
                short.push(i as u32);
            } else {
                polish(v, i, li, ld);
            }
        }
        affected = short;
    }
    if !affected.is_empty() {
        let (ri, rd) = match cells {
            Some((cl, probes)) => cl.search(v, sq, *probes, Some((&affected, &keep)), k, true, c)?,
            None => exact(v, sq, &affected, Some(&keep), k, c)?,
        };
        for (a, &i) in affected.iter().enumerate() {
            let i = i as usize;
            ids[i * k..(i + 1) * k].copy_from_slice(&ri[a * k..(a + 1) * k]);
            dist[i * k..(i + 1) * k].copy_from_slice(&rd[a * k..(a + 1) * k]);
        }
    }
    // Compact: new index of each kept node.
    let mut new_index = vec![NONE; n];
    let mut next = 0u32;
    for i in 0..n {
        if keep[i] {
            new_index[i] = next;
            next += 1;
        }
    }
    let m = next as usize;
    let mut out_ids = try_vec(m * k, NONE)?;
    let mut out_d = try_vec(m * k, f32::INFINITY)?;
    let mut weights = try_vec(m, 0u32)?;
    let mut rows = try_vec(m, 0u32)?;
    for i in 0..n {
        let r = rep[i] as usize;
        let ni = new_index[r] as usize;
        weights[ni] += v.weights()[i];
        if keep[i] {
            rows[ni] = v.kept()[i];
            for t in 0..k {
                let j = ids[i * k + t];
                out_ids[ni * k + t] = if j == NONE { NONE } else { new_index[j as usize] };
                out_d[ni * k + t] = dist[i * k + t];
            }
        } else {
            g.near_duplicate_of.push((v.kept()[i], v.kept()[r]));
        }
    }
    finish_distances(v.metric(), &mut out_d);
    for slot in g.node_of_row.iter_mut() {
        if *slot != NO_NODE {
            *slot = new_index[rep[*slot as usize] as usize];
        }
    }
    if let Some(cells) = g.cells.as_mut() {
        *cells = (0..n).filter(|&i| keep[i]).map(|i| cells[i]).collect();
    }
    tracing::debug!(collapsed = n - m, repaired = affected.len(), "near duplicates");
    g.rows = rows;
    g.weights = weights;
    g.ids = out_ids;
    g.dist = out_d;
    Ok(())
}
