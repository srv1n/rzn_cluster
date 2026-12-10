//! The kNN graph (spec 2.4): exact for small inputs; for large ones, partition with k-means, search each
//! row exactly against its own cell and its own nearest cells, then refine once through neighbours of
//! neighbours (open question 9.1; numbers in `docs/PERFORMANCE.md`, S3). Optional collapse of near
//! duplicates with repair.
//!
//! Graph nodes are the kept rows of the input (see [`Vectors::kept`]), minus any rows collapsed as near
//! duplicates. Neighbour ids are node indices; [`KnnGraph::row`] maps a node back to its input row.

use crate::control::{Control, Stage};
use crate::data::{Metric, Vectors};
use crate::error::{Error, Result, invalid, try_vec};
use crate::guard::NO_NODE;
use crate::kmeans::{self, Init};
use crate::linalg::{BLOCK, dots, push_top};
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
    /// (by centroid distance, chosen per row), then `refine` passes of neighbour-of-neighbour refinement.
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
    /// Nearest other cells searched for each row, besides its own.
    pub probes: usize,
    /// Rows within this distance of an earlier kept row are collapsed onto it (0 turns this off).
    pub dup_eps: f32,
    /// Passes of neighbour-of-neighbour refinement after a partitioned search (spec 2.4, open question
    /// 9.1): each node is compared with its neighbours' neighbours and its reverse neighbours.
    pub refine: usize,
}

impl Default for KnnParams {
    fn default() -> Self {
        KnnParams {
            k: 15,
            method: KnnMethod::Auto,
            exact_below: 30_000,
            cells: None,
            cell_factor: 1.0,
            probes: 8,
            dup_eps: 0.0,
            refine: 1,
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
    let all: Vec<u32> = (0..n as u32).collect();
    let (mut ids, mut dist, cells) = if partitioned {
        let n_cells = p.cells.unwrap_or(((n as f64).sqrt() * p.cell_factor as f64).round() as usize).clamp(1, n);
        let cells = Cells::build(v, n_cells, c)?;
        let probes = p.probes;
        let (mut ids, mut dist) = cells.search(v, &sq, probes, None, p.k, c)?;
        for pass in 0..p.refine {
            (ids, dist) = refine_pass(v, &ids, &dist, p.k, pass, c)?;
        }
        (ids, dist, Some((cells, probes)))
    } else {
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
        collapse(v, &mut g, &sq, &mut ids, &mut dist, p, cells.as_ref(), c)?;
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
    refine(v, &q, &mut ids, &mut dist, k);
    Ok((ids, dist))
}

/// Recomputes each found distance from the difference of the two rows, then re-sorts each list.
///
/// The search ranks candidates by |x|^2 + |y|^2 - 2 x.y (or 1 - x.y), which loses the low digits of
/// small distances to cancellation; near duplicates and distance-0 counts need them.
fn refine(v: &Vectors, q: &[f32], ids: &mut [u32], dist: &mut [f32], k: usize) {
    let d = v.dim();
    let half = if v.metric() == Metric::Cosine { 0.5 } else { 1.0 };
    let mut pairs: Vec<(f32, u32)> = Vec::with_capacity(k);
    let mut buf = Vec::new();
    for (qi, (ri, rd)) in ids.chunks_exact_mut(k).zip(dist.chunks_exact_mut(k)).enumerate() {
        let qrow = &q[qi * d..(qi + 1) * d];
        pairs.clear();
        for &cid in ri.iter() {
            if cid == NONE {
                break;
            }
            let (row, scale) = v.node_row(cid as usize, &mut buf);
            let e: f32 = qrow.iter().zip(row).map(|(&a, &b)| (a - b * scale) * (a - b * scale)).sum();
            pairs.push((e * half, cid));
        }
        pairs.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
        for (t, &(e, cid)) in pairs.iter().enumerate() {
            ri[t] = cid;
            rd[t] = e;
        }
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

/// One pass of neighbour-of-neighbour refinement (the local join of NN-Descent, Dong, Charikar and Li
/// 2011, run once over a snapshot): each node's list is merged with its neighbours' neighbours and its
/// reverse neighbours (at most k, lowest ids first). Every node reads the previous lists and writes only
/// its own, so the result does not depend on thread count.
fn refine_pass(
    v: &Vectors,
    ids: &[u32],
    dist: &[f32],
    k: usize,
    pass: usize,
    c: &Control,
) -> Result<(Vec<u32>, Vec<f32>)> {
    let n = v.n_nodes();
    let _span = tracing::debug_span!("refine", pass).entered();
    // Reverse lists, capped at k per node, in ascending source id (counting sort).
    let mut rcount = try_vec(n + 1, 0usize)?;
    for &j in ids {
        if j != NONE {
            rcount[j as usize + 1] += 1;
        }
    }
    for i in 0..n {
        rcount[i + 1] = rcount[i + 1].min(k) + rcount[i];
    }
    let roff = rcount;
    let mut rev = try_vec(roff[n], NONE)?;
    let mut fill = try_vec(n, 0usize)?;
    for i in 0..n {
        for &j in &ids[i * k..(i + 1) * k] {
            if j == NONE {
                break;
            }
            let j = j as usize;
            if fill[j] < roff[j + 1] - roff[j] {
                rev[roff[j] + fill[j]] = i as u32;
                fill[j] += 1;
            }
        }
    }
    let tracker = c.tracker(Stage::Refine, n as u64);
    c.check()?;
    let mut out_ids = try_vec(n * k, NONE)?;
    let mut out_d = try_vec(n * k, f32::INFINITY)?;
    out_ids.par_chunks_mut(BLOCK * k).zip(out_d.par_chunks_mut(BLOCK * k)).enumerate().try_for_each(
        |(b, (oi, od))| -> Result<()> {
            let mut cand: Vec<u32> = Vec::new();
            let mut bufs = (Vec::new(), Vec::new());
            for (r, (li, ld)) in oi.chunks_exact_mut(k).zip(od.chunks_exact_mut(k)).enumerate() {
                let i = b * BLOCK + r;
                let own = &ids[i * k..(i + 1) * k];
                li.copy_from_slice(own);
                ld.copy_from_slice(&dist[i * k..(i + 1) * k]);
                cand.clear();
                let direct = own.iter().chain(&rev[roff[i]..roff[i + 1]]).copied().filter(|&j| j != NONE);
                for j in direct {
                    cand.push(j);
                    cand.extend(ids[j as usize * k..(j as usize + 1) * k].iter().copied().filter(|&x| x != NONE));
                    cand.extend(rev[roff[j as usize]..roff[j as usize + 1]].iter().copied());
                }
                cand.sort_unstable();
                cand.dedup();
                for &j in &cand {
                    if j as usize == i || own.contains(&j) {
                        continue;
                    }
                    let e = node_dist(v, i, j as usize, &mut bufs);
                    if e <= ld[k - 1] {
                        push_top(li, ld, j, e);
                    }
                }
            }
            tracker.step((oi.len() / k) as u64)
        },
    )?;
    tracker.finish();
    Ok((out_ids, out_d))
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
    let cells = Cells::build(v, n_cells.clamp(1, v.n_nodes().max(1)), c)?;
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
    fn build(v: &Vectors, n_cells: usize, c: &Control) -> Result<Cells> {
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
        let (mut cell_of, _, _) = kmeans::assign(v, &all, &w, &centroids, c)?;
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
        Ok(Cells { cell_of, offsets, members, centroids: kept_centroids })
    }

    /// Searches `queries` (all in `home`) against their home cell and each query's own `probes` nearest
    /// other cells by centroid distance.
    #[allow(clippy::too_many_arguments)]
    fn search_row_probes(
        &self,
        v: &Vectors,
        sq: &[f32],
        home: usize,
        queries: &[u32],
        probes: usize,
        keep: Option<&[bool]>,
        k: usize,
    ) -> Result<(Vec<u32>, Vec<f32>)> {
        let d = v.dim();
        let m = self.len();
        let probes = probes.min(m - 1);
        let (mut ids, mut dist) = search(v, sq, queries, &[self.members(home)], keep, k)?;
        if probes == 0 {
            return Ok((ids, dist));
        }
        let c_sq: Vec<f32> = self.centroids.chunks_exact(d).map(|r| r.iter().map(|x| x * x).sum()).collect();
        let mut q = Vec::new();
        v.gather(queries, &mut q);
        // Probe cells of each query.
        let mut by_cell: Vec<Vec<u32>> = vec![Vec::new(); m];
        let mut out = Vec::new();
        for (qb, qrows) in q.chunks(BLOCK * d).enumerate() {
            let rows = qrows.len() / d;
            out.clear();
            out.resize(rows * m, 0.0);
            dots(qrows, &self.centroids, d, &mut out)?;
            let mut pi = vec![NONE; probes];
            let mut pd = vec![f32::INFINITY; probes];
            for r in 0..rows {
                pi.fill(NONE);
                pd.fill(f32::INFINITY);
                for (j, &dot) in out[r * m..(r + 1) * m].iter().enumerate() {
                    if j != home {
                        push_top(&mut pi, &mut pd, j as u32, c_sq[j] - 2.0 * dot);
                    }
                }
                for &p in &pi {
                    if p != NONE {
                        by_cell[p as usize].push((qb * BLOCK + r) as u32);
                    }
                }
            }
        }
        let mut sub = Vec::new();
        for (cell, local) in by_cell.iter().enumerate() {
            if local.is_empty() {
                continue;
            }
            sub.clear();
            sub.extend(local.iter().map(|&l| queries[l as usize]));
            let (ri, rd) = search(v, sq, &sub, &[self.members(cell)], keep, k)?;
            for (t, &l) in local.iter().enumerate() {
                let l = l as usize;
                let (oi, od) = (&mut ids[l * k..(l + 1) * k], &mut dist[l * k..(l + 1) * k]);
                for (&j, &e) in ri[t * k..(t + 1) * k].iter().zip(&rd[t * k..(t + 1) * k]) {
                    if j == NONE {
                        break;
                    }
                    if e <= od[k - 1] {
                        push_top(oi, od, j, e);
                    }
                }
            }
        }
        Ok((ids, dist))
    }

    /// Searches every cell's members against their home cell and each member's own `probes` nearest
    /// other cells, in parallel over cells.
    /// With `only`, searches just those nodes (grouped by cell) and returns their lists in that order.
    fn search(
        &self,
        v: &Vectors,
        sq: &[f32],
        probes: usize,
        only: Option<(&[u32], &[bool])>,
        k: usize,
        c: &Control,
    ) -> Result<(Vec<u32>, Vec<f32>)> {
        // Queries per cell.
        let groups: Vec<(usize, Vec<u32>)> = match only {
            None => (0..self.len()).map(|cell| (cell, self.members(cell).to_vec())).collect(),
            Some((nodes, _)) => {
                let mut by_cell: Vec<Vec<u32>> = vec![Vec::new(); self.len()];
                for &i in nodes {
                    by_cell[self.cell_of[i as usize] as usize].push(i);
                }
                by_cell.into_iter().enumerate().filter(|(_, q)| !q.is_empty()).collect()
            }
        };
        let keep = only.map(|(_, keep)| keep);
        let total: usize = groups.iter().map(|g| g.1.len()).sum();
        let stage = if only.is_some() { Stage::Repair } else { Stage::Neighbors };
        let tracker = c.tracker(stage, total as u64);
        c.check()?;
        let n = v.n_nodes();
        let (mut ids, mut dist) = match only {
            None => (try_vec(n * k, NONE)?, try_vec(n * k, f32::INFINITY)?),
            Some(_) => (Vec::new(), Vec::new()),
        };
        let mut found: Vec<(u32, Vec<u32>, Vec<f32>)> = Vec::new();
        for batch in groups.chunks(CELL_BATCH) {
            let results: Vec<(Vec<u32>, Vec<f32>)> = batch
                .par_iter()
                .map(|(cell, queries)| {
                    let r = self.search_row_probes(v, sq, *cell, queries, probes, keep, k)?;
                    tracker.step(queries.len() as u64)?;
                    Ok(r)
                })
                .collect::<Result<_>>()?;
            for ((_, queries), (ri, rd)) in batch.iter().zip(results) {
                for (qi, &q) in queries.iter().enumerate() {
                    let (a, b) = (qi * k, (qi + 1) * k);
                    if only.is_none() {
                        let q = q as usize;
                        ids[q * k..(q + 1) * k].copy_from_slice(&ri[a..b]);
                        dist[q * k..(q + 1) * k].copy_from_slice(&rd[a..b]);
                    } else {
                        found.push((q, ri[a..b].to_vec(), rd[a..b].to_vec()));
                    }
                }
            }
        }
        tracker.finish();
        if let Some((nodes, _)) = only {
            // Back to the caller's order.
            found.sort_unstable_by_key(|f| f.0);
            let mut ids = Vec::with_capacity(nodes.len() * k);
            let mut dist = Vec::with_capacity(nodes.len() * k);
            for &i in nodes {
                let pos = found.binary_search_by_key(&i, |f| f.0).map_err(|_| Error::Empty)?;
                ids.extend_from_slice(&found[pos].1);
                dist.extend_from_slice(&found[pos].2);
            }
            return Ok((ids, dist));
        }
        Ok((ids, dist))
    }
}

/// Collapses nodes within `dup_eps` of an earlier kept node onto it, searches again the lists that lost
/// an entry (against kept nodes only), and compacts the graph.
#[allow(clippy::too_many_arguments)]
fn collapse(
    v: &Vectors,
    g: &mut KnnGraph,
    sq: &[f32],
    ids: &mut [u32],
    dist: &mut [f32],
    p: &KnnParams,
    cells: Option<&(Cells, usize)>,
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
    let affected: Vec<u32> = (0..n as u32)
        .filter(|&i| {
            keep[i as usize]
                && ids[i as usize * k..(i as usize + 1) * k].iter().any(|&j| j != NONE && !keep[j as usize])
        })
        .collect();
    if !affected.is_empty() {
        let (ri, rd) = match cells {
            Some((cl, probes)) => cl.search(v, sq, *probes, Some((&affected, &keep)), k, c)?,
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
