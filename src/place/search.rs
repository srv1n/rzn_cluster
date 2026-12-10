//! Neighbours of new rows among the fitted rows (spec 2.13 step 1): the `probes + 1` cells nearest to the
//! new row by centroid, searched exactly, or every fitted row when the model has no cells. New rows are
//! never neighbours of each other, so each row's list depends on that row alone.
//!
//! Candidates are ranked with the block kernel (`|x|² + |y|² − 2 x·y`, or `1 − x·y` under cosine), keeping
//! `k + MARGIN`; their distances are then recomputed from the difference of the two rows and the best `k`
//! kept. The recomputation gives exact zeros for equal rows and makes the final ranking independent of how
//! rows were grouped into kernel blocks.

use super::model::MapModel;
use crate::control::{Control, Stage};
use crate::data::{Metric, Vectors};
use crate::error::{Result, try_vec};
use crate::linalg::{dots, push_top};
use rayon::prelude::*;

/// Candidates kept per row before the exact recomputation, beyond `k`.
const MARGIN: usize = 8;
/// New rows per parallel task.
const GROUP: usize = 512;
/// Fitted rows gathered at once.
const CAND_BLOCK: usize = 4096;
/// Empty slot.
const NONE: u32 = u32::MAX;

/// The fitted side of a search: the model, the fitted vectors and the kept index of each model node.
pub(super) struct Fitted<'a, 'b> {
    pub model: &'a MapModel,
    pub v: &'a Vectors<'b>,
    pub kept_of_node: &'a [u32],
}

/// For each kept row of `q` (in [`Vectors::kept`] order): `k` neighbour node ids of the model and their
/// distances (Euclidean, or 1 − cosine), sorted by (distance, id); empty slots hold `u32::MAX` and
/// infinity.
pub(super) fn neighbours(
    f: &Fitted,
    q: &Vectors,
    k: usize,
    probes: usize,
    c: &Control,
) -> Result<(Vec<u32>, Vec<f32>)> {
    let nq = q.n_nodes();
    let d = q.dim();
    let tracker = c.tracker(Stage::Neighbors, nq as u64);
    c.check()?;
    // Probe cells of each query, and the queries in order of their nearest cell.
    let cells = f.model.n_cells();
    let width = probes.saturating_add(1).min(cells);
    let probe_of: Vec<u32> = if cells > 0 { probe_cells(f.model, q, width)? } else { Vec::new() };
    let mut order: Vec<u32> = (0..nq as u32).collect();
    if cells > 0 {
        order.sort_by_key(|&i| (probe_of[i as usize * width], i));
    }
    let all_nodes: Vec<u32> = if cells == 0 { (0..f.model.n_nodes() as u32).collect() } else { Vec::new() };
    let kk = k + MARGIN;
    let results: Vec<(Vec<u32>, Vec<f32>)> = order
        .par_chunks(GROUP)
        .map(|group| {
            let mut qbuf = Vec::new();
            q.gather(group, &mut qbuf);
            let qsq: Vec<f32> = group.iter().map(|&i| q.node_sq_norm(i as usize)).collect();
            let mut ids = vec![NONE; group.len() * kk];
            let mut dist = vec![f32::INFINITY; group.len() * kk];
            if cells == 0 {
                let local: Vec<u32> = (0..group.len() as u32).collect();
                scan(f, &qbuf, &qsq, &local, &all_nodes, d, kk, &mut ids, &mut dist)?;
            } else {
                // Invert the probe lists: the group's queries per cell.
                let mut by_cell: Vec<(u32, u32)> = Vec::with_capacity(group.len() * width);
                for (l, &i) in group.iter().enumerate() {
                    for &cell in &probe_of[i as usize * width..(i as usize + 1) * width] {
                        by_cell.push((cell, l as u32));
                    }
                }
                by_cell.sort_unstable();
                let mut sub = Vec::new();
                let mut local = Vec::new();
                for run in by_cell.chunk_by(|a, b| a.0 == b.0) {
                    local.clear();
                    local.extend(run.iter().map(|x| x.1));
                    sub.clear();
                    for &l in &local {
                        sub.extend_from_slice(&qbuf[l as usize * d..(l as usize + 1) * d]);
                    }
                    let sub_sq: Vec<f32> = local.iter().map(|&l| qsq[l as usize]).collect();
                    let mut si = vec![NONE; local.len() * kk];
                    let mut sd = vec![f32::INFINITY; local.len() * kk];
                    let seq: Vec<u32> = (0..local.len() as u32).collect();
                    scan(f, &sub, &sub_sq, &seq, f.model.cell(run[0].0 as usize), d, kk, &mut si, &mut sd)?;
                    for (t, &l) in local.iter().enumerate() {
                        let l = l as usize;
                        let (oi, od) = (&mut ids[l * kk..(l + 1) * kk], &mut dist[l * kk..(l + 1) * kk]);
                        for (&j, &e) in si[t * kk..(t + 1) * kk].iter().zip(&sd[t * kk..(t + 1) * kk]) {
                            if j == NONE {
                                break;
                            }
                            push_top(oi, od, j, e);
                        }
                    }
                }
            }
            let out = exact(f, &qbuf, &ids, kk, k, d);
            tracker.step(group.len() as u64)?;
            Ok(out)
        })
        .collect::<Result<_>>()?;
    tracker.finish();
    let mut ids = try_vec(nq * k, NONE)?;
    let mut dist = try_vec(nq * k, f32::INFINITY)?;
    for (group, (gi, gd)) in order.chunks(GROUP).zip(results) {
        for (l, &i) in group.iter().enumerate() {
            let i = i as usize;
            ids[i * k..(i + 1) * k].copy_from_slice(&gi[l * k..(l + 1) * k]);
            dist[i * k..(i + 1) * k].copy_from_slice(&gd[l * k..(l + 1) * k]);
        }
    }
    Ok((ids, dist))
}

/// The `width` cells nearest to each kept row of `q` by centroid, nearest first (ties by cell id).
fn probe_cells(m: &MapModel, q: &Vectors, width: usize) -> Result<Vec<u32>> {
    let d = q.dim();
    let cent = &m.p.centroids;
    let cells = cent.len() / d;
    let c_sq: Vec<f32> = cent.chunks_exact(d).map(|r| r.iter().map(|x| x * x).sum()).collect();
    let nq = q.n_nodes();
    let mut out = try_vec(nq * width, NONE)?;
    out.par_chunks_mut(GROUP * width).enumerate().try_for_each(|(b, o)| -> Result<()> {
        let ids: Vec<u32> = (b * GROUP..(b * GROUP + o.len() / width)).map(|i| i as u32).collect();
        let mut qbuf = Vec::new();
        q.gather(&ids, &mut qbuf);
        let mut prod = vec![0f32; ids.len() * cells];
        dots(&qbuf, cent, d, &mut prod)?;
        let mut pd = vec![f32::INFINITY; width];
        for (r, row) in o.chunks_exact_mut(width).enumerate() {
            pd.fill(f32::INFINITY);
            for (j, &dot) in prod[r * cells..(r + 1) * cells].iter().enumerate() {
                push_top(row, &mut pd, j as u32, c_sq[j] - 2.0 * dot);
            }
        }
        Ok(())
    })?;
    Ok(out)
}

/// Ranks the model nodes `cands` for the queries `qrows` (gathered, `local` their slots in `ids`/`dist`)
/// by the kernel, keeping the best `kk` per query.
#[allow(clippy::too_many_arguments)]
fn scan(
    f: &Fitted,
    qrows: &[f32],
    qsq: &[f32],
    local: &[u32],
    cands: &[u32],
    d: usize,
    kk: usize,
    ids: &mut [u32],
    dist: &mut [f32],
) -> Result<()> {
    let cosine = f.v.metric() == Metric::Cosine;
    let mut kept = Vec::with_capacity(CAND_BLOCK);
    let mut cbuf = Vec::new();
    let mut csq = Vec::with_capacity(CAND_BLOCK);
    let mut out = Vec::new();
    let m = local.len();
    for chunk in cands.chunks(CAND_BLOCK) {
        kept.clear();
        kept.extend(chunk.iter().map(|&node| f.kept_of_node[node as usize]));
        f.v.gather(&kept, &mut cbuf);
        csq.clear();
        csq.extend(kept.iter().map(|&ki| f.v.node_sq_norm(ki as usize)));
        let p = chunk.len();
        out.clear();
        out.resize(m * p, 0.0);
        dots(qrows, &cbuf, d, &mut out)?;
        for (r, &l) in local.iter().enumerate() {
            let l = l as usize;
            let (ri, rd) = (&mut ids[l * kk..(l + 1) * kk], &mut dist[l * kk..(l + 1) * kk]);
            for ((&dot, &node), &cs) in out[r * p..(r + 1) * p].iter().zip(chunk).zip(&csq) {
                let e = if cosine { (1.0 - dot).max(0.0) } else { (qsq[r] + cs - 2.0 * dot).max(0.0) };
                if e <= rd[kk - 1] {
                    push_top(ri, rd, node, e);
                }
            }
        }
    }
    Ok(())
}

/// Recomputes each candidate's distance from the difference of the rows and keeps the best `k` per query.
fn exact(f: &Fitted, qrows: &[f32], ids: &[u32], kk: usize, k: usize, d: usize) -> (Vec<u32>, Vec<f32>) {
    let nq = ids.len() / kk;
    let cosine = f.v.metric() == Metric::Cosine;
    let half = if cosine { 0.5 } else { 1.0 };
    let mut oi = vec![NONE; nq * k];
    let mut od = vec![f32::INFINITY; nq * k];
    let mut buf = Vec::new();
    for r in 0..nq {
        let qrow = &qrows[r * d..(r + 1) * d];
        let (li, ld) = (&mut oi[r * k..(r + 1) * k], &mut od[r * k..(r + 1) * k]);
        for &node in &ids[r * kk..(r + 1) * kk] {
            if node == NONE {
                break;
            }
            let (row, scale) = f.v.node_row(f.kept_of_node[node as usize] as usize, &mut buf);
            let e: f32 = qrow.iter().zip(row).map(|(&a, &b)| (a - b * scale) * (a - b * scale)).sum::<f32>() * half;
            push_top(li, ld, node, e);
        }
        if !cosine {
            for x in ld.iter_mut().filter(|x| x.is_finite()) {
                *x = x.sqrt();
            }
        }
    }
    (oi, od)
}
