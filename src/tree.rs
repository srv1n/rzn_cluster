//! Cluster centroids and the topic tree: Ward's criterion by the nearest-neighbour-chain algorithm.
//!
//! Centroids are weighted means of the kept rows of each cluster (a collapsed duplicate counts through
//! the weight of the row that stands for it), re-normalised under cosine. The tree agglomerates the
//! centroids with Ward's criterion weighted by cluster size (Ward 1963), using the chain algorithm of
//! Murtagh (1983) on a condensed `f64` matrix of Ward costs updated by the Lance-Williams recurrence.
//! The cost of merging clusters `i` and `j` is `S = 2 n_i n_j / (n_i + n_j) * |c_i - c_j|^2` and the
//! dendrogram height is `sqrt(S)`: the same convention as `scipy.cluster.hierarchy.linkage`.

use crate::data::{Labels, Metric, Vectors};
use crate::error::{Error, Result, invalid, try_vec};
use rayon::prelude::*;

/// The most clusters [`topic_tree`] accepts. The distance matrix is `m (m - 1) / 2` values of 8 bytes:
/// 400 MB at this limit.
pub const MAX_TREE_CLUSTERS: usize = 10_000;

/// One centroid per cluster, in label order, with the size of each cluster.
#[derive(Debug, Clone, PartialEq)]
pub struct Centroids {
    data: Vec<f32>,
    dim: usize,
    metric: Metric,
    sizes: Vec<u64>,
}

impl Centroids {
    /// Centroids from parts: `data` holds `sizes.len()` rows of `dim` values. Rows are used as given
    /// (nothing is normalised). Fails on a length mismatch, a non-finite value or a size of 0.
    pub fn from_parts(data: Vec<f32>, dim: usize, metric: Metric, sizes: Vec<u64>) -> Result<Centroids> {
        if dim == 0 || data.len() != sizes.len() * dim {
            return Err(Error::LengthMismatch { expected: sizes.len() * dim, got: data.len() });
        }
        if data.iter().any(|x| !x.is_finite()) {
            return invalid("data", "centroids must be finite");
        }
        if sizes.contains(&0) {
            return invalid("sizes", "every cluster needs a size of at least 1");
        }
        Ok(Centroids { data, dim, metric, sizes })
    }

    /// Number of clusters.
    pub fn len(&self) -> usize {
        self.sizes.len()
    }

    /// True when there are no clusters.
    pub fn is_empty(&self) -> bool {
        self.sizes.is_empty()
    }

    /// Values per centroid.
    pub fn dim(&self) -> usize {
        self.dim
    }

    /// The metric of the vectors the centroids come from.
    pub fn metric(&self) -> Metric {
        self.metric
    }

    /// Centroid of cluster `c`.
    pub fn row(&self, c: usize) -> Option<&[f32]> {
        self.data.get(c * self.dim..(c + 1) * self.dim)
    }

    /// All centroids, row-major.
    pub fn data(&self) -> &[f32] {
        &self.data
    }

    /// Weighted size of each cluster: its rows counted with the duplicates collapsed onto them.
    pub fn sizes(&self) -> &[u64] {
        &self.sizes
    }
}

/// True when row `r` is itself a kept row (not excluded, not collapsed onto another row); returns its
/// position among the kept rows.
pub(crate) fn own_kept(v: &Vectors, r: u32) -> Option<usize> {
    let k = v.kept_index(r as usize)?;
    (v.kept().get(k) == Some(&r)).then_some(k)
}

/// Weighted centroid of the rows `members` and their total weight; normalised under cosine.
pub(crate) fn cluster_centroid(v: &Vectors, members: &[u32], out: &mut [f32]) -> Result<u64> {
    let mut acc = try_vec(v.dim(), 0f64)?;
    let mut total = 0u64;
    let mut buf = Vec::new();
    for &r in members {
        let Some(k) = own_kept(v, r) else { continue };
        let w = v.weights()[k];
        total += u64::from(w);
        let (row, scale) = v.node_row(k, &mut buf);
        let f = f64::from(w) * f64::from(scale);
        for (a, &x) in acc.iter_mut().zip(row) {
            *a += f * f64::from(x);
        }
    }
    if total == 0 {
        return invalid("labels", "a cluster has no kept row");
    }
    let div = match v.metric() {
        Metric::Euclidean => total as f64,
        Metric::Cosine => {
            let n = acc.iter().map(|x| x * x).sum::<f64>().sqrt();
            if n > 0.0 { n } else { 1.0 }
        }
    };
    for (o, a) in out.iter_mut().zip(&acc) {
        *o = (a / div) as f32;
    }
    Ok(total)
}

/// One centroid per cluster: the mean of its kept rows weighted by duplicate counts, re-normalised to
/// unit length under cosine. Excluded rows and noise are not counted; collapsed duplicates count through
/// the weight of the row that stands for them (labels of the duplicates themselves are not read).
///
/// ```
/// use rzn_cluster::{centroids, Label, Labels, Metric, Vectors};
/// let data = [0.0, 0.0, 2.0, 0.0, 10.0, 10.0];
/// let v = Vectors::new(&data, 2, Metric::Euclidean).unwrap();
/// let l = Labels::from_labels(&[Label::Cluster(0), Label::Cluster(0), Label::Cluster(1)]).unwrap();
/// let c = centroids(&v, &l).unwrap();
/// assert_eq!(c.row(0), Some(&[1.0, 0.0][..]));
/// assert_eq!(c.sizes(), &[2, 1]);
/// ```
pub fn centroids(v: &Vectors, labels: &Labels) -> Result<Centroids> {
    if labels.len() != v.len() {
        return Err(Error::LengthMismatch { expected: v.len(), got: labels.len() });
    }
    let m = labels.n_clusters();
    if m == 0 {
        return Err(Error::Empty);
    }
    let d = v.dim();
    let _span = tracing::info_span!("centroids", n = v.len(), d, k = m).entered();
    let start = std::time::Instant::now();
    let mut data = try_vec(m.saturating_mul(d), 0f32)?;
    let mut sizes = try_vec(m, 0u64)?;
    data.par_chunks_mut(d).zip(sizes.par_iter_mut()).enumerate().try_for_each(|(c, (out, size))| {
        *size = cluster_centroid(v, labels.members(c as u32), out)?;
        Ok::<(), Error>(())
    })?;
    tracing::debug!(elapsed_ms = start.elapsed().as_millis() as u64, "centroids done");
    Ok(Centroids { data, dim: d, metric: v.metric(), sizes })
}

/// One merge of the dendrogram, in the convention of `scipy.cluster.hierarchy.linkage`: clusters
/// `0..m` are the leaves and merge `i` creates cluster `m + i`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Merge {
    /// The smaller id of the two merged nodes.
    pub left: u32,
    /// The larger id of the two merged nodes.
    pub right: u32,
    /// Ward height: `sqrt(2 n_a n_b / (n_a + n_b)) * |c_a - c_b|`.
    pub height: f64,
    /// Weighted size of the new node.
    pub size: u64,
}

#[derive(Debug, Clone, PartialEq)]
struct Level {
    sizes: Vec<u64>,
    assignment: Vec<u32>,
    parents: Vec<u32>,
}

/// Clusters, then the groups and categories above them, from cuts of one Ward dendrogram.
///
/// Level 0 is the clusters. Level `l >= 1` has the number of nodes asked for in `level_sizes[l - 1]`.
/// Because the cuts come from one dendrogram, every node of level `l` lies inside one node of level
/// `l + 1`. The default is the empty tree (no levels), which `topic_map` returns when there is no cluster.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct TopicTree {
    levels: Vec<Level>,
    merges: Vec<Merge>,
}

impl TopicTree {
    /// Number of levels, level 0 (the clusters) included.
    pub fn n_levels(&self) -> usize {
        self.levels.len()
    }

    /// Number of nodes at `level` (0 past the top).
    pub fn level_len(&self, level: usize) -> usize {
        self.levels.get(level).map_or(0, |l| l.sizes.len())
    }

    /// Weighted size of each node of `level`.
    pub fn sizes(&self, level: usize) -> &[u64] {
        self.levels.get(level).map_or(&[], |l| &l.sizes)
    }

    /// For each node of `level`, its parent node in `level + 1`. Empty for the top level.
    pub fn parents(&self, level: usize) -> &[u32] {
        self.levels.get(level).map_or(&[], |l| &l.parents)
    }

    /// For each cluster (level 0 node), its node at `level`.
    pub fn assignment(&self, level: usize) -> &[u32] {
        self.levels.get(level).map_or(&[], |l| &l.assignment)
    }

    /// The dendrogram, ordered by height: `m - 1` merges for `m` clusters.
    pub fn merges(&self) -> &[Merge] {
        &self.merges
    }
}

struct RawMerge {
    a: u32,
    b: u32,
    height: f64,
    size: u64,
}

fn find(parent: &mut [u32], mut x: usize) -> usize {
    while parent[x] as usize != x {
        parent[x] = parent[parent[x] as usize];
        x = parent[x] as usize;
    }
    x
}

#[inline]
fn tri(m: usize, i: usize, j: usize) -> usize {
    let (i, j) = if i < j { (i, j) } else { (j, i) };
    i * m - i * (i + 1) / 2 + j - i - 1
}

/// Ward linkage by the nearest-neighbour chain; merges in height order (heights made monotone).
fn ward(c: &Centroids) -> Result<Vec<RawMerge>> {
    let (m, d) = (c.len(), c.dim);
    let mut size: Vec<f64> = c.sizes.iter().map(|&s| s as f64).collect();
    let mut dist = try_vec(m * (m - 1) / 2, 0f64)?;
    {
        // One slice per row i of the condensed matrix: entries for j > i.
        let mut rows: Vec<&mut [f64]> = Vec::with_capacity(m);
        let mut rest = dist.as_mut_slice();
        for i in 0..m {
            let (row, tail) = rest.split_at_mut(m - 1 - i);
            rows.push(row);
            rest = tail;
        }
        rows.par_iter_mut().enumerate().for_each(|(i, row)| {
            let xi = &c.data[i * d..(i + 1) * d];
            for (o, j) in row.iter_mut().zip(i + 1..m) {
                let xj = &c.data[j * d..(j + 1) * d];
                let sq: f64 = xi.iter().zip(xj).map(|(&a, &b)| (f64::from(a) - f64::from(b)).powi(2)).sum();
                *o = 2.0 * size[i] * size[j] / (size[i] + size[j]) * sq;
            }
        });
    }
    let mut slot_height = try_vec(m, 0f64)?;
    let mut chain: Vec<usize> = Vec::new();
    let mut merges = Vec::with_capacity(m - 1);
    let mut first = 0usize;
    for _ in 0..m - 1 {
        if chain.is_empty() {
            while size[first] == 0.0 {
                first += 1;
            }
            chain.push(first);
        }
        let (x, y, s_xy) = loop {
            let x = chain[chain.len() - 1];
            let prev = (chain.len() > 1).then(|| chain[chain.len() - 2]);
            let (mut y, mut cur) = match prev {
                Some(p) => (p, dist[tri(m, x, p)]),
                None => (usize::MAX, f64::INFINITY),
            };
            for j in 0..m {
                if size[j] == 0.0 || j == x {
                    continue;
                }
                let dj = dist[tri(m, x, j)];
                if dj < cur || y == usize::MAX {
                    cur = dj;
                    y = j;
                }
            }
            if prev == Some(y) {
                break (x, y, cur);
            }
            chain.push(y);
        };
        chain.pop();
        chain.pop();
        let (lo, hi) = (x.min(y), x.max(y));
        let (nx, ny) = (size[lo], size[hi]);
        let height = s_xy.max(0.0).sqrt().max(slot_height[lo]).max(slot_height[hi]);
        for k in 0..m {
            if size[k] == 0.0 || k == lo || k == hi {
                continue;
            }
            let nk = size[k];
            let s = ((nk + nx) * dist[tri(m, k, lo)] + (nk + ny) * dist[tri(m, k, hi)] - nk * s_xy) / (nk + nx + ny);
            dist[tri(m, k, hi)] = s.max(0.0);
        }
        size[lo] = 0.0;
        size[hi] = nx + ny;
        slot_height[hi] = height;
        merges.push(RawMerge { a: lo as u32, b: hi as u32, height, size: (nx + ny).round() as u64 });
    }
    merges.sort_by(|p, q| p.height.total_cmp(&q.height));
    Ok(merges)
}

/// Ward dendrogram of the centroids, cut at each size of `level_sizes`.
///
/// `level_sizes` lists the node counts of the levels above the clusters, from most to fewest, for
/// example `[50, 10]`. Entries must be at least 1 and strictly decreasing. Entries that are not below
/// the number of clusters are dropped (the level would repeat the clusters), so a small map yields fewer
/// levels instead of an error. Fails with [`Error::TooLarge`] above [`MAX_TREE_CLUSTERS`] clusters.
///
/// ```
/// use rzn_cluster::{topic_tree, Centroids, Metric};
/// let data = vec![0.0, 0.1, 5.0, 5.1];
/// let c = Centroids::from_parts(data, 1, Metric::Euclidean, vec![1, 1, 1, 1]).unwrap();
/// let t = topic_tree(&c, &[2]).unwrap();
/// assert_eq!(t.assignment(1), &[0, 0, 1, 1]);
/// ```
pub fn topic_tree(c: &Centroids, level_sizes: &[usize]) -> Result<TopicTree> {
    let m = c.len();
    if m == 0 {
        return Err(Error::Empty);
    }
    if m > MAX_TREE_CLUSTERS {
        return Err(Error::TooLarge { what: "clusters in the topic tree", limit: MAX_TREE_CLUSTERS, got: m });
    }
    for (i, &s) in level_sizes.iter().enumerate() {
        if s == 0 {
            return invalid("level_sizes", "every level needs at least 1 node");
        }
        if i > 0 && s >= level_sizes[i - 1] {
            return invalid("level_sizes", "must be strictly decreasing");
        }
    }
    let _span = tracing::info_span!("topic_tree", k = m, d = c.dim).entered();
    let start = std::time::Instant::now();
    let raw = if m > 1 { ward(c)? } else { Vec::new() };

    let mut levels = vec![Level { sizes: c.sizes.clone(), assignment: (0..m as u32).collect(), parents: Vec::new() }];
    let mut parent: Vec<u32> = (0..m as u32).collect();
    let mut applied = 0usize;
    for &target in level_sizes.iter().filter(|&&s| s < m) {
        while m - applied > target {
            let r = &raw[applied];
            let (ra, rb) = (find(&mut parent, r.a as usize), find(&mut parent, r.b as usize));
            parent[ra] = rb as u32;
            applied += 1;
        }
        let mut node_of_root = try_vec(m, u32::MAX)?;
        let mut assignment = try_vec(m, 0u32)?;
        let mut sizes = Vec::new();
        for i in 0..m {
            let root = find(&mut parent, i);
            if node_of_root[root] == u32::MAX {
                node_of_root[root] = sizes.len() as u32;
                sizes.push(0u64);
            }
            let node = node_of_root[root];
            assignment[i] = node;
            sizes[node as usize] += c.sizes[i];
        }
        // Parents of the previous level's nodes: any member's node here.
        let below = levels.len() - 1;
        let mut up = try_vec(levels[below].sizes.len(), 0u32)?;
        for i in (0..m).rev() {
            up[levels[below].assignment[i] as usize] = assignment[i];
        }
        levels[below].parents = up;
        levels.push(Level { sizes, assignment, parents: Vec::new() });
    }

    // Dendrogram with scipy's node ids.
    let mut uf: Vec<u32> = (0..m as u32).collect();
    let mut id_of_root: Vec<u32> = (0..m as u32).collect();
    let mut merges = Vec::with_capacity(raw.len());
    for (k, r) in raw.iter().enumerate() {
        let (ra, rb) = (find(&mut uf, r.a as usize), find(&mut uf, r.b as usize));
        let (ia, ib) = (id_of_root[ra], id_of_root[rb]);
        merges.push(Merge { left: ia.min(ib), right: ia.max(ib), height: r.height, size: r.size });
        uf[ra] = rb as u32;
        id_of_root[rb] = (m + k) as u32;
    }
    tracing::debug!(elapsed_ms = start.elapsed().as_millis() as u64, levels = levels.len(), "topic tree done");
    Ok(TopicTree { levels, merges })
}
