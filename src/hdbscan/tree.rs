//! From spanning-tree edges to clusters: single-linkage hierarchy, condensed tree, stability, selection,
//! membership strengths and persistence.
//!
//! Input is any list of weighted edges over n nodes (a spanning tree, a forest, or a graph: edges that would
//! close a cycle are skipped, as in Kruskal's algorithm), each node's weight and core distance. Components
//! left unjoined are joined at infinite distance, so they split at the root (spec 2.6).
//!
//! **Equal distances merge together.** All edges of one distance are applied as one step, and every
//! component they join becomes a child of one node. The binary trees of `scipy` and `scikit-learn` instead
//! order such merges by their position in the edge list, which can move a small group between a cluster
//! and noise. Taking them together makes the hierarchy a function of the distances alone, whichever spanning
//! tree was found; this is the level-set definition of HDBSCAN* (Campello and others 2013).
//!
//! **Weighted leaves.** A node of weight w stands for w identical rows at mutual-reachability distance equal
//! to its core distance from each other. Below its core distance it is w single rows, so it counts as a
//! group of w only between its core distance and the distance at which it joins anything. With this rule
//! the result equals HDBSCAN on the uncollapsed rows.

use super::Selection;
use crate::control::{Control, Stage};
use crate::error::{Error, Result, invalid, try_vec};
use rayon::prelude::*;

/// An edge of mutual-reachability distance `w` between nodes `a` and `b`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Edge {
    pub a: u32,
    pub b: u32,
    pub w: f32,
}

/// Per-node result of [`clusters_from_edges`].
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct NodeClusters {
    /// Cluster of each node (ids 0..k in order of the condensed tree), `None` for noise.
    pub labels: Vec<Option<u32>>,
    /// Membership strength of each node in [0, 1]; 0 for noise.
    pub strength: Vec<f32>,
    /// Persistence of each cluster, by id.
    pub persistence: Vec<f32>,
}

const NONE: u32 = u32::MAX;

/// Union-find with path halving and union by size.
pub(crate) struct UnionFind {
    parent: Vec<u32>,
    size: Vec<u32>,
}

impl UnionFind {
    pub(crate) fn new(n: usize) -> Result<Self> {
        let mut parent = try_vec(n, 0u32)?;
        for (i, p) in parent.iter_mut().enumerate() {
            *p = i as u32;
        }
        Ok(UnionFind { parent, size: try_vec(n, 1u32)? })
    }

    pub(crate) fn find(&mut self, mut x: u32) -> u32 {
        while self.parent[x as usize] != x {
            let g = self.parent[self.parent[x as usize] as usize];
            self.parent[x as usize] = g;
            x = g;
        }
        x
    }

    pub(crate) fn union(&mut self, a: u32, b: u32) {
        let (mut a, mut b) = (self.find(a), self.find(b));
        if a == b {
            return;
        }
        if self.size[a as usize] < self.size[b as usize] {
            std::mem::swap(&mut a, &mut b);
        }
        self.parent[b as usize] = a;
        self.size[a as usize] += self.size[b as usize];
    }
}

/// The single-linkage hierarchy with equal-distance merges taken together. Leaves are nodes `0..n`;
/// internal nodes follow in the order they were formed; the root is last.
struct Hierarchy {
    n: usize,
    /// Distance at which internal node `n + i` formed (infinite for a root joining components).
    level: Vec<f32>,
    /// Weight under each node.
    size: Vec<u64>,
    /// Children of internal node `n + i`: `children[start[i]..start[i + 1]]`, ascending.
    start: Vec<u32>,
    children: Vec<u32>,
    root: u32,
}

impl Hierarchy {
    fn kids(&self, x: u32) -> &[u32] {
        let i = x as usize - self.n;
        &self.children[self.start[i] as usize..self.start[i + 1] as usize]
    }
}

fn build(weights: &[u32], edges: &[Edge]) -> Result<Hierarchy> {
    let n = weights.len();
    let mut uf = UnionFind::new(n)?;
    // Tree node of the component whose union-find root is r.
    let mut comp = try_vec(n, 0u32)?;
    for (i, c) in comp.iter_mut().enumerate() {
        *c = i as u32;
    }
    let mut parent = try_vec(2 * n, NONE)?;
    let mut size = try_vec(2 * n, 0u64)?;
    for (s, &w) in size.iter_mut().zip(weights) {
        *s = w as u64;
    }
    let mut level: Vec<f32> = Vec::new();
    let mut fresh = try_vec(n, NONE)?;
    let mut seen = try_vec(n, false)?;
    let mut pairs: Vec<(u32, u32)> = Vec::new();
    let mut touched: Vec<u32> = Vec::new();
    let mut next = n as u32;
    for group in edges.chunk_by(|x, y| x.w.to_bits() == y.w.to_bits()) {
        pairs.clear();
        for e in group {
            let (ra, rb) = (uf.find(e.a), uf.find(e.b));
            if ra != rb {
                pairs.push((ra, rb));
            }
        }
        if pairs.is_empty() {
            continue;
        }
        for &(ra, rb) in &pairs {
            uf.union(ra, rb);
        }
        touched.clear();
        for &(ra, rb) in &pairs {
            for r in [ra, rb] {
                if !seen[r as usize] {
                    seen[r as usize] = true;
                    touched.push(r);
                }
            }
        }
        for &r in &touched {
            let root = uf.find(r) as usize;
            if fresh[root] == NONE {
                fresh[root] = next;
                next += 1;
                level.push(group[0].w);
            }
            let x = fresh[root];
            let child = comp[r as usize];
            parent[child as usize] = x;
            size[x as usize] += size[child as usize];
        }
        for &r in &touched {
            seen[r as usize] = false;
            let root = uf.find(r) as usize;
            if fresh[root] != NONE {
                comp[root] = fresh[root];
                fresh[root] = NONE;
            }
        }
    }
    // Join what is left at infinite distance.
    let mut roots: Vec<u32> = (0..n as u32).filter(|&i| uf.parent[i as usize] == i).map(|i| comp[i as usize]).collect();
    roots.sort_unstable();
    let root = if roots.len() > 1 {
        let x = next;
        next += 1;
        level.push(f32::INFINITY);
        for &r in &roots {
            parent[r as usize] = x;
            size[x as usize] += size[r as usize];
        }
        x
    } else {
        roots.first().copied().ok_or(Error::Empty)?
    };
    let internal = next as usize - n;
    let mut start = try_vec(internal + 1, 0u32)?;
    for &p in &parent[..next as usize] {
        if p != NONE {
            start[p as usize - n + 1] += 1;
        }
    }
    for i in 0..internal {
        start[i + 1] += start[i];
    }
    let mut fill = start.clone();
    let mut children = try_vec(start[internal] as usize, 0u32)?;
    for (x, &p) in parent[..next as usize].iter().enumerate() {
        if p != NONE {
            let slot = &mut fill[p as usize - n];
            children[*slot as usize] = x as u32;
            *slot += 1;
        }
    }
    size.truncate(next as usize);
    Ok(Hierarchy { n, level, size, start, children, root })
}

/// The density level of a distance.
fn lambda(d: f32) -> f64 {
    if d > 0.0 { 1.0 / d as f64 } else { f64::INFINITY }
}

/// Condensed-tree clusters and where each node left them.
struct Condensed {
    parent: Vec<u32>,
    birth: Vec<f64>,
    stability: Vec<f64>,
    size: Vec<u64>,
    /// Largest finite density level among the rows of each cluster (points leaving it, children born).
    death: Vec<f64>,
    has_child: Vec<bool>,
    /// Cluster each node left, and the density level at which it left.
    point_cluster: Vec<u32>,
    point_lambda: Vec<f64>,
}

impl Condensed {
    fn row(&mut self, c: u32, lam: f64, weight: u64) {
        let c = c as usize;
        if lam > self.birth[c] {
            self.stability[c] += (lam - self.birth[c]) * weight as f64;
        }
        if lam.is_finite() && lam > self.death[c] {
            self.death[c] = lam;
        }
    }

    fn new_cluster(&mut self, parent: u32, lam: f64, size: u64) -> u32 {
        let id = self.parent.len() as u32;
        self.parent.push(parent);
        self.birth.push(lam);
        self.stability.push(0.0);
        self.size.push(size);
        self.death.push(0.0);
        self.has_child.push(false);
        id
    }
}

fn condense(h: &Hierarchy, core: &[f32], min_size: u64) -> Result<Condensed> {
    let n = h.n;
    let mut t = Condensed {
        parent: vec![NONE],
        birth: vec![0.0],
        stability: vec![0.0],
        size: vec![h.size[h.root as usize]],
        death: vec![0.0],
        has_child: vec![false],
        point_cluster: try_vec(n, 0u32)?,
        point_lambda: try_vec(n, 0f64)?,
    };
    let mut stack: Vec<(u32, u32)> = vec![(h.root, 0)];
    let mut sub: Vec<u32> = Vec::new();
    while let Some((x, c)) = stack.pop() {
        if (x as usize) < n {
            // A weighted leaf that stayed a group: its rows separate at its core distance.
            let lam = lambda(core[x as usize]);
            t.point_cluster[x as usize] = c;
            t.point_lambda[x as usize] = lam;
            t.row(c, lam, h.size[x as usize]);
            continue;
        }
        let dist = h.level[x as usize - n];
        let lam = lambda(dist);
        let big = |ch: u32| h.size[ch as usize] >= min_size && !((ch as usize) < n && core[ch as usize] >= dist);
        let n_big = h.kids(x).iter().filter(|&&ch| big(ch)).count();
        for &ch in h.kids(x).iter().rev() {
            if big(ch) {
                if n_big >= 2 {
                    let size = h.size[ch as usize];
                    let id = t.new_cluster(c, lam, size);
                    t.row(c, lam, size);
                    t.has_child[c as usize] = true;
                    stack.push((ch, id));
                } else {
                    stack.push((ch, c));
                }
                continue;
            }
            // Every leaf under a small child leaves cluster c here.
            sub.clear();
            sub.push(ch);
            while let Some(y) = sub.pop() {
                if (y as usize) < n {
                    t.point_cluster[y as usize] = c;
                    t.point_lambda[y as usize] = lam;
                    t.row(c, lam, h.size[y as usize]);
                } else {
                    sub.extend_from_slice(h.kids(y));
                }
            }
        }
    }
    Ok(t)
}

/// Which clusters are selected; the root never is.
fn select(t: &Condensed, selection: Selection) -> Vec<bool> {
    let k = t.parent.len();
    let mut selected = vec![false; k];
    match selection {
        Selection::Leaf => {
            for c in 1..k {
                selected[c] = !t.has_child[c];
            }
        }
        Selection::ExcessOfMass => {
            // A cluster is chosen over its children unless their summed (already resolved) stability is
            // strictly larger, as in scikit-learn; a chosen cluster hides every descendant.
            let mut stab = t.stability.clone();
            let mut child_sum = vec![0f64; k];
            let mut chose = vec![false; k];
            for c in (1..k).rev() {
                if child_sum[c] > stab[c] {
                    stab[c] = child_sum[c];
                } else {
                    chose[c] = true;
                }
                child_sum[t.parent[c] as usize] += stab[c];
            }
            let mut hidden = vec![false; k];
            for c in 1..k {
                let p = t.parent[c] as usize;
                hidden[c] = hidden[p] || (p != 0 && chose[p]);
                selected[c] = chose[c] && !hidden[c];
            }
        }
    }
    selected
}

/// Clusters of `weights.len()` nodes from `edges`. `core` is each node's core distance (it bounds every
/// edge at the node from below). Edges may be in any order and may include infinite weights.
pub(crate) fn clusters_from_edges(
    weights: &[u32],
    core: &[f32],
    mut edges: Vec<Edge>,
    min_cluster_size: usize,
    selection: Selection,
    c: &Control,
) -> Result<NodeClusters> {
    let n = weights.len();
    if core.len() != n {
        return Err(Error::LengthMismatch { expected: n, got: core.len() });
    }
    if n == 0 {
        return Err(Error::Empty);
    }
    if min_cluster_size < 2 {
        return invalid("min_cluster_size", "must be at least 2");
    }
    if let Some(e) = edges.iter().find(|e| e.a as usize >= n || e.b as usize >= n || e.w.is_nan() || e.w < 0.0) {
        return invalid("edges", format!("edge ({}, {}, {}) is out of range or not a distance", e.a, e.b, e.w));
    }
    let _span = tracing::info_span!("condense", n, edges = edges.len(), min_cluster_size).entered();
    let start = std::time::Instant::now();
    let tracker = c.tracker(Stage::Condense, 3);
    edges.par_sort_unstable_by(|x, y| x.w.total_cmp(&y.w).then(x.a.cmp(&y.a)).then(x.b.cmp(&y.b)));
    tracker.step(1)?;
    let h = build(weights, &edges)?;
    drop(edges);
    tracker.step(1)?;
    let t = condense(&h, core, min_cluster_size as u64)?;
    let selected = select(&t, selection);
    let k = t.parent.len();
    // Each cluster's nearest selected ancestor (itself included), as a compact id.
    let mut label_of = vec![NONE; k];
    let mut compact = vec![NONE; k];
    let mut n_sel = 0u32;
    for cl in 0..k {
        if selected[cl] {
            compact[cl] = n_sel;
            n_sel += 1;
            label_of[cl] = cl as u32;
        } else if cl > 0 {
            label_of[cl] = label_of[t.parent[cl] as usize];
        }
    }
    let mut labels = try_vec(n, None)?;
    let mut strength = try_vec(n, 0f32)?;
    for i in 0..n {
        let s = label_of[t.point_cluster[i] as usize];
        if s == NONE {
            continue;
        }
        labels[i] = Some(compact[s as usize]);
        let (lam, death) = (t.point_lambda[i], t.death[s as usize]);
        strength[i] = if lam.is_infinite() || death <= 0.0 { 1.0 } else { (lam.min(death) / death) as f32 };
    }
    let max_lambda = t.death.iter().fold(0f64, |a, &b| a.max(b));
    let mut persistence = Vec::with_capacity(n_sel as usize);
    for cl in (0..k).filter(|&cl| selected[cl]) {
        let s = t.stability[cl];
        let denom = t.size[cl] as f64 * max_lambda;
        persistence.push(if s.is_infinite() || denom <= 0.0 { 1.0 } else { (s / denom).clamp(0.0, 1.0) as f32 });
    }
    tracker.finish();
    tracing::debug!(
        n,
        clusters = n_sel,
        tree_clusters = k,
        elapsed_ms = start.elapsed().as_millis() as u64,
        "condense"
    );
    Ok(NodeClusters { labels, strength, persistence })
}
