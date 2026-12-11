//! NN-Descent's local join (Dong, Charikar and Li 2011) on the block kernel, run to convergence from the
//! lists of the partitioned search.
//!
//! Each round, every node's list entries not yet joined ("new") and those already joined ("old"), with the
//! reverse of both, sampled as pynndescent samples them (at most `sample` of each, by a priority hashed
//! from the pair and the round), make the node's local set. The rows of the local set are gathered once and their dot
//! products computed by one small kernel call: new against new and new against old. Each pair is a
//! candidate for both of its ends' lists. A pair is compared once, through a contiguous block, instead of
//! one scattered row read per distance as in the earlier refinement pass.
//!
//! Determinism: nodes are joined in batches, in a fixed order (cell by cell). Within a batch every join
//! reads the lists as they were at the batch's start, and the candidates are merged afterwards. A list
//! keeps the best `K` of the ids it has seen, each at its smallest distance, ranked by (distance, id): the
//! result of merging a set of candidates does not depend on the order they arrive in, so the lists do
//! not depend on the thread count.

use super::NONE;
use super::codes::Space;
use crate::control::{Control, Stage};
use crate::error::{Result, try_vec};
use rayon::prelude::*;

/// Nodes joined per batch (the lists are merged between batches).
const BATCH: usize = 1 << 15;
/// New sets at least this large are joined in two halves.
const SPLIT_NEW: usize = 16;
/// Nodes per parallel task inside a batch.
const TASK: usize = 128;

/// Parameters of the descent.
#[derive(Debug, Clone, Copy)]
pub(super) struct DescentParams {
    /// Most rounds.
    pub rounds: usize,
    /// Most new (and most old) entries of each node's local set, forward and reverse together.
    pub sample: usize,
    /// Stop when a round changes fewer than this share of all list entries.
    pub delta: f64,
}

/// Candidate entries for the lists: (list owner, neighbour, distance).
type Proposals = Vec<(u32, u32, f32)>;

/// Runs the descent on lists of `kk` entries per node (`ids`, `dist`; sorted by (distance, id), distances
/// as `space` measures them), visiting nodes in `order`. Returns the rounds run.
#[allow(clippy::too_many_arguments)]
pub(super) fn descent<S: Space>(
    space: &S,
    n: usize,
    ids: &mut [u32],
    dist: &mut [f32],
    kk: usize,
    p: DescentParams,
    order: &[u32],
    c: &Control,
) -> Result<usize> {
    let s = p.sample.max(1);
    let _span = tracing::debug_span!("descent", kk, rounds = p.rounds, sample = s).entered();
    let mut fresh = try_vec(n * kk, true)?;
    for (f, &j) in fresh.iter_mut().zip(ids.iter()) {
        *f = j != NONE;
    }
    let tracker = c.tracker(Stage::Refine, (n as u64).saturating_mul(p.rounds as u64));
    let mut done = 0;
    for round in 0..p.rounds {
        c.check()?;
        let t0 = std::time::Instant::now();
        // Candidate sets (NN-Descent's sampling, as pynndescent does it): every list entry u -> j gets a
        // priority hashed from the pair and the round, and is a candidate of both u and j. Each node keeps
        // the `s` candidates of lowest priority among its forward and reverse entries: old ones (joined
        // in an earlier round) and new ones. A forward entry kept in its own node's new set is joined now
        // and becomes old; a new entry not kept stays new for a later round.
        let salt = round as u64;
        if !ids.iter().zip(&fresh).any(|(&j, &f)| f && j != NONE) {
            break;
        }
        let (rold, rnew) = Csr::reverse(ids, &fresh, kk, s, salt);
        let olds = Csr::select(&Fwd { ids, fresh: &fresh, kk, new: false }, &rold, s, salt);
        drop(rold);
        let news = Csr::select_new(ids, &mut fresh, kk, &rnew, s, salt);
        drop(rnew);
        let t1 = t0.elapsed().as_secs_f64();
        let (mut changed, mut proposed) = (0usize, 0usize);
        let (mut tj, mut ta, mut pairs) = (0f64, 0f64, 0f64);
        for batch in order.chunks(BATCH) {
            let tb = std::time::Instant::now();
            let ids_r: &[u32] = ids;
            let dist_r: &[f32] = dist;
            let job = |nodes: &[u32]| -> Result<(Proposals, f64)> {
                let mut out = Vec::new();
                let mut sc = Scratch::<S>::default();
                let mut work = 0f64;
                for &u in nodes {
                    let u = u as usize;
                    sc.new.clear();
                    sc.new.extend_from_slice(news.of(u));
                    if sc.new.is_empty() {
                        continue;
                    }
                    sc.new.sort_unstable();
                    sc.old.clear();
                    sc.old.extend_from_slice(olds.of(u));
                    // Old entries that are also new are joined as new.
                    let newset = &sc.new;
                    sc.old.retain(|j| newset.binary_search(j).is_err());
                    work += (sc.new.len() * (sc.new.len() + sc.old.len())) as f64;
                    local_join(space, ids_r, dist_r, kk, &mut sc, &mut out)?;
                }
                out.shrink_to_fit();
                Ok((out, work))
            };
            let ups: Vec<(Proposals, f64)> = batch.par_chunks(TASK).map(job).collect::<Result<_>>()?;
            pairs += ups.iter().map(|x| x.1).sum::<f64>();
            let ups: Vec<Proposals> = ups.into_iter().map(|x| x.0).collect();
            tj += tb.elapsed().as_secs_f64();
            let tb = std::time::Instant::now();
            proposed += ups.iter().map(Vec::len).sum::<usize>();
            changed += apply(ids, dist, &mut fresh, kk, &ups, n)?;
            ta += tb.elapsed().as_secs_f64();
            tracker.step(batch.len() as u64)?;
        }
        done = round + 1;
        tracing::debug!(round, proposed, changed, pairs, sample_s = t1, join_s = tj, apply_s = ta, "descent round");
        if (changed as f64) < p.delta * (n * kk) as f64 {
            break;
        }
    }
    tracker.finish();
    Ok(done)
}

struct Scratch<S: Space> {
    new: Vec<u32>,
    old: Vec<u32>,
    all: Vec<u32>,
    rows: Vec<S::Elem>,
    dists: Vec<f32>,
    worst: Vec<f32>,
    tmp: S::Tmp,
}

impl<S: Space> Default for Scratch<S> {
    fn default() -> Self {
        Scratch {
            new: Vec::new(),
            old: Vec::new(),
            all: Vec::new(),
            rows: Vec::new(),
            dists: Vec::new(),
            worst: Vec::new(),
            tmp: S::Tmp::default(),
        }
    }
}

/// Lists of node ids per node, without padding, in parts of `block` nodes each kept as built (no copy
/// into one array, so building does not hold the lists twice): node `u`'s are, in part `u / block` and
/// with `i = u % block`, `ids[off[i]..off[i + 1]]`.
struct Csr {
    block: usize,
    parts: Vec<(Vec<u32>, Vec<u32>)>,
}

/// The priority of the pair (a, b) in a round: a hash, the same from either end.
fn priority(a: u32, b: u32, salt: u64) -> u32 {
    let (lo, hi) = if a < b { (a, b) } else { (b, a) };
    let mut z = (u64::from(lo) << 32 | u64::from(hi)) ^ salt.wrapping_mul(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    ((z ^ (z >> 31)) >> 32) as u32
}

/// Target ranges the reverse lists are built in (a fixed number, so the work does not depend on threads).
const RANGES: usize = 64;
/// Nodes per parallel chunk when building lists.
const CHUNK: usize = 4096;

impl Csr {
    fn of(&self, u: usize) -> &[u32] {
        let (off, ids) = &self.parts[u / self.block];
        let i = u % self.block;
        &ids[off[i] as usize..off[i + 1] as usize]
    }

    /// Lists built per chunk of nodes in parallel and joined in node order.
    fn build(n: usize, f: impl Fn(usize, &mut Vec<u32>) + Sync) -> Csr {
        let parts: Vec<(Vec<u32>, Vec<u32>)> = (0..n.div_ceil(CHUNK))
            .into_par_iter()
            .map(|ch| {
                let (mut lens, mut out) = (Vec::with_capacity(CHUNK), Vec::new());
                for u in ch * CHUNK..((ch + 1) * CHUNK).min(n) {
                    let before = out.len();
                    f(u, &mut out);
                    lens.push((out.len() - before) as u32);
                }
                (lens, out)
            })
            .collect();
        Self::join(CHUNK, parts)
    }

    /// Parts of (list lengths, ids), `block` nodes each, into lists: lengths become offsets and the ids
    /// are trimmed to their length.
    fn join(block: usize, parts: Vec<(Vec<u32>, Vec<u32>)>) -> Csr {
        let parts = parts
            .into_par_iter()
            .map(|(lens, mut ids)| {
                let mut off = Vec::with_capacity(lens.len() + 1);
                off.push(0u32);
                let mut at = 0u32;
                for l in lens {
                    at += l;
                    off.push(at);
                }
                ids.shrink_to_fit();
                (off, ids)
            })
            .collect();
        Csr { block, parts }
    }

    /// The reverse lists of the old and of the new list entries, each list the `s` entries of lowest
    /// priority (then lowest id). The entries are bucketed by target range in one pass over fixed chunks of
    /// sources, then each range's buckets are joined and sorted (S20: scanning every entry once per range
    /// was a fifth of the descent's time).
    fn reverse(ids: &[u32], fresh: &[bool], kk: usize, s: usize, salt: u64) -> (Csr, Csr) {
        let n = ids.len() / kk;
        let per = n.div_ceil(RANGES).max(1);
        // Per chunk of sources: for each target range, the (target - lo, source) entries of each kind.
        type Buckets = Vec<(Vec<u64>, Vec<u64>)>;
        let chunks: Vec<Buckets> = (0..n.div_ceil(CHUNK))
            .into_par_iter()
            .map(|ch| {
                let mut b: Buckets = (0..RANGES).map(|_| (Vec::new(), Vec::new())).collect();
                for u in ch * CHUNK..((ch + 1) * CHUNK).min(n) {
                    let (li, lf) = (&ids[u * kk..(u + 1) * kk], &fresh[u * kk..(u + 1) * kk]);
                    for (&t, &f) in li.iter().zip(lf) {
                        if t == NONE {
                            break;
                        }
                        let t = t as usize;
                        let r = t / per;
                        let e = ((t - r * per) as u64) << 32 | u as u64;
                        if f { b[r].1.push(e) } else { b[r].0.push(e) }
                    }
                }
                for (o, w) in &mut b {
                    o.shrink_to_fit();
                    w.shrink_to_fit();
                }
                b
            })
            .collect();
        // Buckets by range, then chunk.
        let mut by_range: Vec<Vec<(Vec<u64>, Vec<u64>)>> =
            (0..RANGES).map(|_| Vec::with_capacity(chunks.len())).collect();
        for b in chunks {
            for (r, pair) in b.into_iter().enumerate() {
                by_range[r].push(pair);
            }
        }
        type Part = ((Vec<u32>, Vec<u32>), (Vec<u32>, Vec<u32>));
        let parts: Vec<Part> = by_range
            .into_par_iter()
            .enumerate()
            .map(|(r, buckets)| {
                let (lo, hi) = (r * per, ((r + 1) * per).min(n));
                if lo >= hi {
                    return Default::default();
                }
                let (no, nn) = buckets.iter().fold((0, 0), |a, b| (a.0 + b.0.len(), a.1 + b.1.len()));
                let (mut old, mut new) = (Vec::with_capacity(no), Vec::with_capacity(nn));
                for (o, w) in buckets {
                    old.extend_from_slice(&o);
                    new.extend_from_slice(&w);
                }
                let mut keys = Vec::new();
                let mut lists = |mut ent: Vec<u64>| {
                    ent.sort_unstable();
                    let mut lens = vec![0u32; hi - lo];
                    let mut out = Vec::new();
                    for group in ent.chunk_by(|a, b| a >> 32 == b >> 32) {
                        let t = (group[0] >> 32) as usize;
                        if group.len() <= s {
                            out.extend(group.iter().map(|&e| e as u32));
                            lens[t] = group.len() as u32;
                        } else {
                            let tg = (t + lo) as u32;
                            keys.clear();
                            keys.extend(
                                group
                                    .iter()
                                    .map(|&e| u64::from(priority(e as u32, tg, salt)) << 32 | (e & 0xFFFF_FFFF)),
                            );
                            keys.select_nth_unstable(s - 1);
                            out.extend(keys[..s].iter().map(|&k| k as u32));
                            lens[t] = s as u32;
                        }
                    }
                    (lens, out)
                };
                let o = lists(old);
                let nw = lists(new);
                (o, nw)
            })
            .collect();
        let (po, pn): (Vec<_>, Vec<_>) = parts.into_iter().unzip();
        (Self::join(per, po), Self::join(per, pn))
    }

    /// Each node's `s` candidates of lowest priority among its forward entries `f` and reverse entries `r`.
    fn select(f: &Fwd, r: &Csr, s: usize, salt: u64) -> Csr {
        let n = f.ids.len() / f.kk;
        Self::build(n, |u, out| pick(u, f.of(u), r.of(u), s, salt, &mut Vec::new(), out))
    }

    /// As [`Csr::select`] for the new entries of the lists, marking the forward entries kept as old.
    fn select_new(ids: &[u32], fresh: &mut [bool], kk: usize, r: &Csr, s: usize, salt: u64) -> Csr {
        let n = ids.len() / kk;
        // Chunks own their nodes' flags.
        let mut flags: Vec<&mut [bool]> = fresh.chunks_mut(CHUNK * kk).collect();
        let parts: Vec<(Vec<u32>, Vec<u32>)> = flags
            .par_iter_mut()
            .enumerate()
            .map(|(ch, fl)| {
                let (mut lens, mut out, mut cand) = (Vec::with_capacity(CHUNK), Vec::new(), Vec::new());
                for u in ch * CHUNK..((ch + 1) * CHUNK).min(n) {
                    let before = out.len();
                    let li = &ids[u * kk..(u + 1) * kk];
                    let lf = &mut fl[(u - ch * CHUNK) * kk..(u - ch * CHUNK + 1) * kk];
                    let fwd = li.iter().zip(lf.iter()).take_while(|(j, _)| **j != NONE).filter(|(_, f)| **f);
                    pick(u, fwd.map(|(j, _)| *j), r.of(u), s, salt, &mut cand, &mut out);
                    for &j in &out[before..] {
                        if let Some(t) = li.iter().position(|&x| x == j) {
                            lf[t] = false;
                        }
                    }
                    lens.push((out.len() - before) as u32);
                }
                (lens, out)
            })
            .collect();
        Self::join(CHUNK, parts)
    }
}

/// The list entries of one kind (new or old), read in place: node `u`'s are its list's ids whose flag
/// is `new`.
struct Fwd<'a> {
    ids: &'a [u32],
    fresh: &'a [bool],
    kk: usize,
    new: bool,
}

impl Fwd<'_> {
    fn of(&self, u: usize) -> impl Iterator<Item = u32> + '_ {
        let (li, lf) = (&self.ids[u * self.kk..(u + 1) * self.kk], &self.fresh[u * self.kk..(u + 1) * self.kk]);
        li.iter().zip(lf).take_while(|(j, _)| **j != NONE).filter(|(_, f)| **f == self.new).map(|(j, _)| *j)
    }
}

/// Node `u`'s `s` candidates of lowest priority (then lowest id) among `fwd` and `rev`, each once.
fn pick(
    u: usize,
    fwd: impl Iterator<Item = u32>,
    rev: &[u32],
    s: usize,
    salt: u64,
    cand: &mut Vec<(u32, u32)>,
    out: &mut Vec<u32>,
) {
    cand.clear();
    cand.extend(fwd.chain(rev.iter().copied()).map(|j| (priority(u as u32, j, salt), j)));
    cand.sort_unstable();
    cand.dedup_by_key(|e| e.1);
    let before = out.len();
    for &(_, j) in cand.iter() {
        if out.len() - before == s {
            break;
        }
        if !out[before..].contains(&j) {
            out.push(j);
        }
    }
}

/// The local join of one node: its new set against itself and against its old set. Pairs closer than an
/// end's current worst entry are proposed to that end, as (end, other, distance).
fn local_join<S: Space>(
    space: &S,
    ids: &[u32],
    dist: &[f32],
    kk: usize,
    sc: &mut Scratch<S>,
    out: &mut Proposals,
) -> Result<()> {
    let w = space.width();
    let nn = sc.new.len();
    sc.all.clear();
    sc.all.extend_from_slice(&sc.new);
    sc.all.extend_from_slice(&sc.old);
    let m = sc.all.len();
    if m < 2 {
        return Ok(());
    }
    space.gather(&sc.all, &mut sc.rows);
    sc.worst.clear();
    sc.worst.extend(sc.all.iter().map(|&a| dist[a as usize * kk + kk - 1]));
    let list = |a: u32| &ids[a as usize * kk..(a as usize + 1) * kk];
    // New rows lo..hi against rows lo..m (pairs above the diagonal only). Two halves of the new rows
    // skip most of the new-against-new block below the diagonal.
    let half = if nn >= SPLIT_NEW { nn / 2 } else { nn };
    for (lo, hi) in [(0, half), (half, nn)] {
        if lo == hi {
            continue;
        }
        let cols = m - lo;
        space.cross(
            &sc.rows[lo * w..hi * w],
            &sc.all[lo..hi],
            &sc.rows[lo * w..],
            &sc.all[lo..],
            &mut sc.dists,
            &mut sc.tmp,
        )?;
        for i in lo..hi {
            let a = sc.all[i];
            let wa = sc.worst[i];
            let row = &sc.dists[(i - lo) * cols..(i - lo + 1) * cols];
            for j in i + 1..m {
                let b = sc.all[j];
                let e = row[j - lo];
                if e < wa && !list(a).contains(&b) {
                    out.push((a, b, e));
                }
                if e < sc.worst[j] && !list(b).contains(&a) {
                    out.push((b, a, e));
                }
            }
        }
    }
    Ok(())
}

/// Merges the proposals into the lists; returns the entries that changed.
fn apply(
    ids: &mut [u32],
    dist: &mut [f32],
    fresh: &mut [bool],
    kk: usize,
    ups: &[Proposals],
    n: usize,
) -> Result<usize> {
    let mut cnt = try_vec(n + 1, 0usize)?;
    for list in ups {
        for &(t, _, _) in list {
            cnt[t as usize + 1] += 1;
        }
    }
    for i in 0..n {
        cnt[i + 1] += cnt[i];
    }
    let total = cnt[n];
    if total == 0 {
        return Ok(0);
    }
    let mut flat = try_vec(total, (0u32, 0f32))?;
    let mut fill = cnt.clone();
    for list in ups {
        for &(t, j, e) in list {
            flat[fill[t as usize]] = (j, e);
            fill[t as usize] += 1;
        }
    }
    let changed = ids
        .par_chunks_mut(kk)
        .zip(dist.par_chunks_mut(kk))
        .zip(fresh.par_chunks_mut(kk))
        .enumerate()
        .map(|(t, ((li, ld), lf))| {
            let mut ch = 0;
            for &(j, e) in &flat[cnt[t]..cnt[t + 1]] {
                ch += usize::from(insert(li, ld, lf, j, e));
            }
            ch
        })
        .sum();
    Ok(changed)
}

/// Inserts (`e`, `j`) into a list sorted by (distance, id) that keeps each id once at its smallest
/// distance; the entry is marked new. False when the list is unchanged.
#[inline]
fn insert(li: &mut [u32], ld: &mut [f32], lf: &mut [bool], j: u32, e: f32) -> bool {
    let k = li.len();
    let better = |a: (f32, u32), b: (f32, u32)| a.0 < b.0 || (a.0 == b.0 && a.1 < b.1);
    if !better((e, j), (ld[k - 1], li[k - 1])) {
        return false;
    }
    let mut end = k;
    if let Some(p) = li.iter().position(|&x| x == j) {
        if e >= ld[p] {
            return false;
        }
        // Remove the old entry; the last slot is free.
        li.copy_within(p + 1..k, p);
        ld.copy_within(p + 1..k, p);
        lf.copy_within(p + 1..k, p);
        end = k - 1;
        li[end] = NONE;
        ld[end] = f32::INFINITY;
        lf[end] = false;
    }
    let mut pos = end.min(k - 1);
    while pos > 0 && better((e, j), (ld[pos - 1], li[pos - 1])) {
        li[pos] = li[pos - 1];
        ld[pos] = ld[pos - 1];
        lf[pos] = lf[pos - 1];
        pos -= 1;
    }
    li[pos] = j;
    ld[pos] = e;
    lf[pos] = true;
    true
}
