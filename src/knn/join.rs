//! The partitioned search: every query against its home cell and its own `probes` nearest other cells,
//! organised by the cell searched. Each cell's rows are gathered once and joined with every query that
//! searches it (its own rows and the rows that probe it), so the kernel sees large blocks and the rows of
//! a cell are not gathered again for each home cell that probes it (S14: that gather and the small blocks
//! it made were most of the step's time).
//!
//! Lists are ranked by the kernel's distances and merged by (distance, id), which does not depend on the
//! order the cells finish in; each list's distances are then recomputed from the row differences
//! ([`super::polish`]). Every cell's work is fixed by the partition, so the bytes do not depend on the
//! thread count.

use super::{CAND_BLOCK, Cells, NONE, polish};
use crate::control::{Control, Stage};
use crate::data::{Metric, Vectors};
use crate::error::{Result, try_vec};
use crate::linalg::{BLOCK, dots, push_top};
use rayon::prelude::*;

/// Query-cell pairs joined per parallel batch (bounds the results held before they are merged).
const BATCH_PAIRS: usize = 1 << 18;

impl Cells {
    /// Searches every cell's members (or, with `only`, just those nodes, against nodes marked in its
    /// mask) against their home cell and each one's own `probes` nearest other cells by centroid.
    /// Lists come back in node order, or in the order of `only`'s nodes. With `exact`, each list's
    /// distances are recomputed from the row differences ([`polish`]); without, they stay the kernel's.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn search(
        &self,
        v: &Vectors,
        sq: &[f32],
        probes: usize,
        only: Option<(&[u32], &[bool])>,
        k: usize,
        exact: bool,
        c: &Control,
    ) -> Result<(Vec<u32>, Vec<f32>)> {
        let m = self.len();
        let probes = probes.min(m.saturating_sub(1));
        // Queries grouped by home cell: positions starts[h]..starts[h + 1] of `queries`.
        let (queries, starts): (Vec<u32>, Vec<usize>) = match only {
            None => (self.members.clone(), self.offsets.clone()),
            Some((nodes, _)) => {
                let mut starts = vec![0usize; m + 1];
                for &i in nodes {
                    starts[self.cell_of[i as usize] as usize + 1] += 1;
                }
                for h in 0..m {
                    starts[h + 1] += starts[h];
                }
                let mut fill = starts.clone();
                let mut q = try_vec(nodes.len(), 0u32)?;
                for &i in nodes {
                    let h = self.cell_of[i as usize] as usize;
                    q[fill[h]] = i;
                    fill[h] += 1;
                }
                (q, starts)
            }
        };
        let keep = only.map(|(_, keep)| keep);
        let stage = if only.is_some() { Stage::Repair } else { Stage::Neighbors };
        let nq = queries.len();
        // Every query joins its home cell and exactly `probes` other cells.
        let tracker = c.tracker(stage, (nq as u64).saturating_mul(probes as u64 + 1));
        c.check()?;

        // Each query's probe cells, then the positions of the queries probing each cell (ascending).
        let per_home: Vec<Vec<u32>> = match (&self.near, only) {
            // Found with the assignment: the lists of each home cell's members, in member order.
            (Some((t, near)), None) if *t == probes => (0..m)
                .into_par_iter()
                .map(|h| {
                    queries[starts[h]..starts[h + 1]]
                        .iter()
                        .flat_map(|&q| near[q as usize * t..(q as usize + 1) * t].iter().copied())
                        .collect()
                })
                .collect(),
            _ => (0..m)
                .into_par_iter()
                .map(|h| self.probe_cells(v, h, &queries[starts[h]..starts[h + 1]], probes))
                .collect::<Result<_>>()?,
        };
        let mut pstart = vec![0usize; m + 1];
        for list in &per_home {
            for &p in list.iter().filter(|&&p| p != NONE) {
                pstart[p as usize + 1] += 1;
            }
        }
        for cell in 0..m {
            pstart[cell + 1] += pstart[cell];
        }
        let mut probing = try_vec(pstart[m], 0u32)?;
        let mut fill = pstart.clone();
        for (h, list) in per_home.iter().enumerate() {
            for (t, &p) in list.iter().enumerate() {
                if p != NONE {
                    probing[fill[p as usize]] = (starts[h] + t / probes.max(1)) as u32;
                    fill[p as usize] += 1;
                }
            }
        }
        drop(per_home);

        let pairs_of = |cell: usize| (starts[cell + 1] - starts[cell]) + (pstart[cell + 1] - pstart[cell]);
        c.check()?;
        // Lists are stored by node without `only` (positions are a permutation of the nodes), by position
        // with it.
        let slot = |p: usize| if only.is_none() { queries[p] as usize } else { p };
        let mut ids = try_vec(nq * k, NONE)?;
        let mut dist = try_vec(nq * k, f32::INFINITY)?;
        let mut cell = 0;
        while cell < m {
            let mut end = cell;
            let mut pairs = 0;
            while end < m && (end == cell || pairs + pairs_of(end) <= BATCH_PAIRS) {
                pairs += pairs_of(end);
                end += 1;
            }
            let results: Vec<(Vec<u32>, Vec<u32>, Vec<f32>)> = (cell..end)
                .into_par_iter()
                .map(|cl| {
                    let pos: Vec<u32> = (starts[cl] as u32..starts[cl + 1] as u32)
                        .chain(probing[pstart[cl]..pstart[cl + 1]].iter().copied())
                        .collect();
                    let (ri, rd) = join(v, sq, &queries, &pos, self.members(cl), keep, k)?;
                    tracker.step(pos.len() as u64)?;
                    Ok((pos, ri, rd))
                })
                .collect::<Result<_>>()?;
            // Merged in parallel over ranges of lists; each range takes the entries of every result that
            // fall in it. Cells hold distinct rows, so a list never sees an id twice.
            let per = nq.div_ceil(64).max(1);
            ids.par_chunks_mut(per * k).zip(dist.par_chunks_mut(per * k)).enumerate().for_each(|(r, (ci, cd))| {
                let lo = r * per;
                for (pos, ri, rd) in &results {
                    for (t, &p) in pos.iter().enumerate() {
                        let p = slot(p as usize);
                        if p < lo || p >= lo + ci.len() / k {
                            continue;
                        }
                        let at = (p - lo) * k;
                        let (oi, od) = (&mut ci[at..at + k], &mut cd[at..at + k]);
                        for (&j, &e) in ri[t * k..(t + 1) * k].iter().zip(&rd[t * k..(t + 1) * k]) {
                            if j == NONE || e > od[k - 1] {
                                break;
                            }
                            push_top(oi, od, j, e);
                        }
                    }
                }
            });
            cell = end;
        }
        tracker.finish();
        let node_at = |at: usize| if only.is_none() { at } else { queries[at] as usize };
        if exact {
            ids.par_chunks_mut(k)
                .zip(dist.par_chunks_mut(k))
                .enumerate()
                .for_each(|(at, (ri, rd))| polish(v, node_at(at), ri, rd));
        }
        let Some((nodes, _)) = only else {
            return Ok((ids, dist));
        };
        // Back to the caller's order.
        let mut by_node: Vec<(u32, u32)> = queries.iter().enumerate().map(|(p, &q)| (q, p as u32)).collect();
        by_node.sort_unstable();
        let order: Vec<u32> =
            nodes.iter().map(|&i| by_node.get(by_node.partition_point(|e| e.0 < i)).map_or(0, |e| e.1)).collect();
        Ok(reorder(&order, &ids, &dist, k))
    }

    /// The `probes` nearest cells other than `home` of each query (all in `home`), by centroid distance;
    /// `probes` entries per query, `NONE` where there are fewer cells.
    fn probe_cells(&self, v: &Vectors, home: usize, queries: &[u32], probes: usize) -> Result<Vec<u32>> {
        let mut out = vec![NONE; queries.len() * probes];
        if probes == 0 || queries.is_empty() {
            return Ok(out);
        }
        let d = v.dim();
        let m = self.len();
        let c_sq: Vec<f32> = self.centroids.chunks_exact(d).map(|r| r.iter().map(|x| x * x).sum()).collect();
        let (mut q, mut dots_out) = (Vec::new(), Vec::new());
        let mut pd = vec![f32::INFINITY; probes];
        for (b, block) in queries.chunks(BLOCK).enumerate() {
            v.gather(block, &mut q);
            dots_out.clear();
            dots_out.resize(block.len() * m, 0.0);
            dots(&q, &self.centroids, d, &mut dots_out)?;
            for r in 0..block.len() {
                let at = (b * BLOCK + r) * probes;
                let pi = &mut out[at..at + probes];
                pd.fill(f32::INFINITY);
                for (j, &dot) in dots_out[r * m..(r + 1) * m].iter().enumerate() {
                    if j != home {
                        push_top(pi, &mut pd, j as u32, c_sq[j] - 2.0 * dot);
                    }
                }
            }
        }
        Ok(out)
    }
}

/// Top-k of the queries at positions `pos` of `queries` among the members of one cell (those `keep`
/// marks, when given), skipping each query itself; ranked by the kernel's distances (squared Euclidean
/// or 1 - cosine).
fn join(
    v: &Vectors,
    sq: &[f32],
    queries: &[u32],
    pos: &[u32],
    members: &[u32],
    keep: Option<&[bool]>,
    k: usize,
) -> Result<(Vec<u32>, Vec<f32>)> {
    let d = v.dim();
    let cosine = v.metric() == Metric::Cosine;
    let mut ids = vec![NONE; pos.len() * k];
    let mut dist = vec![f32::INFINITY; pos.len() * k];
    let filtered: Vec<u32>;
    let cands: &[u32] = match keep {
        Some(keep) => {
            filtered = members.iter().copied().filter(|&j| keep[j as usize]).collect();
            &filtered
        }
        None => members,
    };
    if cands.is_empty() {
        return Ok((ids, dist));
    }
    let chunks: Vec<&[u32]> = cands.chunks(CAND_BLOCK).collect();
    let (mut cbuf, mut qbuf, mut qids, mut out) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    if chunks.len() == 1 {
        v.gather(chunks[0], &mut cbuf);
    }
    for (b, block) in pos.chunks(BLOCK).enumerate() {
        qids.clear();
        qids.extend(block.iter().map(|&p| queries[p as usize]));
        v.gather(&qids, &mut qbuf);
        for chunk in &chunks {
            if chunks.len() > 1 {
                v.gather(chunk, &mut cbuf);
            }
            let p = chunk.len();
            out.clear();
            out.resize(qids.len() * p, 0.0);
            dots(&qbuf, &cbuf, d, &mut out)?;
            for (r, &qid) in qids.iter().enumerate() {
                let qi = b * BLOCK + r;
                let qs = sq[qid as usize];
                let (ri, rd) = (&mut ids[qi * k..(qi + 1) * k], &mut dist[qi * k..(qi + 1) * k]);
                for (&dot, &cid) in out[r * p..(r + 1) * p].iter().zip(*chunk) {
                    if cid == qid {
                        continue;
                    }
                    let e = if cosine { (1.0 - dot).max(0.0) } else { (qs + sq[cid as usize] - 2.0 * dot).max(0.0) };
                    if e <= rd[k - 1] {
                        push_top(ri, rd, cid, e);
                    }
                }
            }
        }
    }
    Ok((ids, dist))
}

/// The lists at positions `order` of (`ids`, `dist`), in that order.
fn reorder(order: &[u32], ids: &[u32], dist: &[f32], k: usize) -> (Vec<u32>, Vec<f32>) {
    let mut oi = Vec::with_capacity(order.len() * k);
    let mut od = Vec::with_capacity(order.len() * k);
    for &p in order {
        let p = p as usize;
        oi.extend_from_slice(&ids[p * k..(p + 1) * k]);
        od.extend_from_slice(&dist[p * k..(p + 1) * k]);
    }
    (oi, od)
}
