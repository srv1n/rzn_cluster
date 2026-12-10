//! Borrowed input vectors, the metric, and labels.

use crate::error::{Error, Result, try_vec};
use crate::guard::{self, InputReport, NO_NODE};

/// How two rows are compared.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Metric {
    /// 1 minus the cosine of the angle. Rows are normalised when they are read.
    Cosine,
    /// Euclidean distance.
    Euclidean,
}

/// A borrowed row-major n by `dim` `f32` matrix, with the result of the input guards.
///
/// Construction runs the guards once, in parallel, and never copies the data. Every step works on the
/// *kept* rows: rows that are neither excluded nor collapsed onto an earlier identical row. A kept row
/// carries a weight: 1 plus the number of rows collapsed onto it.
#[derive(Debug, Clone)]
pub struct Vectors<'a> {
    data: &'a [f32],
    dim: usize,
    metric: Metric,
    norms: Vec<f32>,
    nodes: Vec<u32>,
    weights: Vec<u32>,
    node_of_row: Vec<u32>,
    report: InputReport,
}

impl<'a> Vectors<'a> {
    /// Wraps `data` as rows of `dim` values. Fails only on shape: `dim` of 0, a length that is not a
    /// multiple of `dim`, or more than `u32::MAX` rows. Bad rows are excluded and reported, not errors.
    ///
    /// ```
    /// use rzn_cluster::{Metric, Vectors};
    /// let data = [1.0, 0.0, 0.0, 1.0, f32::NAN, 1.0, 1.0, 0.0];
    /// let v = Vectors::new(&data, 2, Metric::Cosine).unwrap();
    /// assert_eq!(v.len(), 4);
    /// assert_eq!(v.report().kept, 2); // row 2 has a NaN, row 3 repeats row 0
    /// ```
    pub fn new(data: &'a [f32], dim: usize, metric: Metric) -> Result<Self> {
        if dim == 0 || data.len() % dim != 0 {
            return Err(Error::Shape { len: data.len(), dim });
        }
        let n = data.len() / dim;
        if n >= u32::MAX as usize {
            return Err(Error::TooLarge { what: "row count", limit: u32::MAX as usize - 1, got: n });
        }
        let g = guard::run(data, n, dim, metric)?;
        Ok(Vectors {
            data,
            dim,
            metric,
            norms: g.norms,
            nodes: g.nodes,
            weights: g.weights,
            node_of_row: g.node_of_row,
            report: g.report,
        })
    }

    /// Rows in the input, including excluded and collapsed rows.
    pub fn len(&self) -> usize {
        self.node_of_row.len()
    }

    /// True when the input has no rows.
    pub fn is_empty(&self) -> bool {
        self.node_of_row.is_empty()
    }

    /// Values per row.
    pub fn dim(&self) -> usize {
        self.dim
    }

    /// The metric.
    pub fn metric(&self) -> Metric {
        self.metric
    }

    /// What the guards did.
    pub fn report(&self) -> &InputReport {
        &self.report
    }

    /// Row `i` as given.
    pub fn row(&self, i: usize) -> Option<&'a [f32]> {
        self.data.get(i * self.dim..(i + 1) * self.dim)
    }

    /// The kept rows, ascending.
    pub fn kept(&self) -> &[u32] {
        &self.nodes
    }

    /// The weight of each kept row, in the order of [`Vectors::kept`].
    pub fn weights(&self) -> &[u32] {
        &self.weights
    }

    /// The position in [`Vectors::kept`] that stands for row `i` (its own, or its representative's), or
    /// `None` when the row is excluded.
    pub fn kept_index(&self, i: usize) -> Option<usize> {
        match self.node_of_row.get(i) {
            Some(&k) if k != NO_NODE => Some(k as usize),
            _ => None,
        }
    }

    pub(crate) fn data(&self) -> &'a [f32] {
        self.data
    }

    pub(crate) fn node_of_row(&self) -> &[u32] {
        &self.node_of_row
    }

    /// Number of kept rows.
    pub(crate) fn n_nodes(&self) -> usize {
        self.nodes.len()
    }

    /// Copies the kept rows `ids` (node indices) into `out`, normalised under cosine.
    pub(crate) fn gather(&self, ids: &[u32], out: &mut Vec<f32>) {
        let d = self.dim;
        out.clear();
        out.reserve(ids.len() * d);
        for &id in ids {
            let r = self.nodes[id as usize] as usize;
            let row = &self.data[r * d..(r + 1) * d];
            match self.metric {
                Metric::Euclidean => out.extend_from_slice(row),
                Metric::Cosine => {
                    let inv = 1.0 / self.norms[r];
                    out.extend(row.iter().map(|x| x * inv));
                }
            }
        }
    }

    /// Copies the kept rows `start..end` (node indices) into `out`, normalised under cosine.
    pub(crate) fn gather_range(&self, start: usize, end: usize, out: &mut Vec<f32>) {
        let d = self.dim;
        out.clear();
        out.reserve((end - start) * d);
        for &r in &self.nodes[start..end] {
            let r = r as usize;
            let row = &self.data[r * d..(r + 1) * d];
            match self.metric {
                Metric::Euclidean => out.extend_from_slice(row),
                Metric::Cosine => {
                    let inv = 1.0 / self.norms[r];
                    out.extend(row.iter().map(|x| x * inv));
                }
            }
        }
    }

    /// Kept row `id` as given, and the factor [`Vectors::gather`] multiplies it by (1 / norm under
    /// cosine, 1 otherwise).
    pub(crate) fn node_row(&self, id: usize) -> (&'a [f32], f32) {
        let r = self.nodes[id] as usize;
        let scale = match self.metric {
            Metric::Euclidean => 1.0,
            Metric::Cosine => 1.0 / self.norms[r],
        };
        (&self.data[r * self.dim..(r + 1) * self.dim], scale)
    }

    /// Squared norm of kept row `id` as [`Vectors::gather`] returns it (1 under cosine).
    pub(crate) fn node_sq_norm(&self, id: usize) -> f32 {
        match self.metric {
            Metric::Cosine => 1.0,
            Metric::Euclidean => {
                let n = self.norms[self.nodes[id] as usize];
                n * n
            }
        }
    }

    /// Squared norms of all kept rows as gathered.
    pub(crate) fn node_sq_norms(&self) -> Result<Vec<f32>> {
        let mut out = try_vec(self.nodes.len(), 0f32)?;
        for (i, o) in out.iter_mut().enumerate() {
            *o = self.node_sq_norm(i);
        }
        Ok(out)
    }
}

/// The label of one input row.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Label {
    /// Member of cluster `id`.
    Cluster(u32),
    /// Kept, but in no cluster.
    Noise,
    /// Excluded by the input guards.
    Excluded,
}

pub(crate) const NOISE: u32 = u32::MAX - 1;
pub(crate) const EXCLUDED: u32 = u32::MAX;

/// One label per input row, with the members of each cluster.
///
/// Cluster ids run from 0 to `n_clusters() - 1` in the order of each cluster's smallest row id, so the
/// same partition always gets the same ids.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Labels {
    of_row: Vec<u32>,
    offsets: Vec<u32>,
    members: Vec<u32>,
    noise: Vec<u32>,
}

impl Labels {
    /// Builds labels for every row from one label per kept row (`None` is noise). Returns the labels and,
    /// for each input cluster id, its new id (`u32::MAX` for ids with no member).
    pub(crate) fn from_nodes(v: &Vectors, node_labels: &[Option<u32>]) -> Result<(Labels, Vec<u32>)> {
        let n = v.len();
        let max_id = node_labels.iter().flatten().max().map_or(0, |&m| m as usize + 1);
        // New ids in order of each cluster's smallest row: walk rows in order.
        let mut new_id = try_vec(max_id, u32::MAX)?;
        let mut next = 0u32;
        let mut of_row = try_vec(n, EXCLUDED)?;
        for (r, slot) in of_row.iter_mut().enumerate() {
            let node = v.node_of_row[r];
            if node == NO_NODE {
                continue;
            }
            *slot = match node_labels.get(node as usize).copied().flatten() {
                None => NOISE,
                Some(old) => {
                    let id = &mut new_id[old as usize];
                    if *id == u32::MAX {
                        *id = next;
                        next += 1;
                    }
                    *id
                }
            };
        }
        Ok((Self::from_of_row(of_row, next as usize)?, new_id))
    }

    /// Builds labels from one [`Label`] per row, for example labels an engine stored from an earlier run.
    /// Cluster ids are renumbered in the order of each cluster's smallest row, as everywhere else, so
    /// two labelings of the same partition are equal.
    ///
    /// ```
    /// use rzn_cluster::{Label, Labels};
    /// let l = Labels::from_labels(&[Label::Cluster(3), Label::Noise, Label::Cluster(3), Label::Cluster(1)]).unwrap();
    /// assert_eq!(l.get(3), Label::Cluster(1));
    /// assert_eq!(l.members(0), &[0, 2]);
    /// ```
    ///
    /// Fails when a cluster id is not below the number of rows.
    pub fn from_labels(labels: &[Label]) -> Result<Labels> {
        let n = labels.len();
        let mut new_id = try_vec(n, u32::MAX)?;
        let mut next = 0u32;
        let mut of_row = try_vec(n, EXCLUDED)?;
        for (slot, &l) in of_row.iter_mut().zip(labels) {
            *slot = match l {
                Label::Excluded => EXCLUDED,
                Label::Noise => NOISE,
                Label::Cluster(c) => {
                    let Some(id) = new_id.get_mut(c as usize) else {
                        return crate::error::invalid("labels", format!("cluster id {c} is not below the {n} rows"));
                    };
                    if *id == u32::MAX {
                        *id = next;
                        next += 1;
                    }
                    *id
                }
            };
        }
        Self::from_of_row(of_row, next as usize)
    }

    /// Builds labels from one raw label per row (a cluster id below `k`, [`NOISE`] or [`EXCLUDED`]),
    /// keeping the ids as given. `place` uses it so placed rows carry the model's cluster ids.
    pub(crate) fn from_of_row(of_row: Vec<u32>, k: usize) -> Result<Labels> {
        let mut offsets = try_vec(k + 1, 0u32)?;
        let mut noise = Vec::new();
        for (r, &l) in of_row.iter().enumerate() {
            if l == NOISE {
                noise.push(r as u32);
            } else if l != EXCLUDED {
                offsets[l as usize + 1] += 1;
            }
        }
        for i in 0..k {
            offsets[i + 1] += offsets[i];
        }
        let mut fill = offsets.clone();
        let mut members = try_vec(offsets[k] as usize, 0u32)?;
        for (r, &l) in of_row.iter().enumerate() {
            if l != NOISE && l != EXCLUDED {
                members[fill[l as usize] as usize] = r as u32;
                fill[l as usize] += 1;
            }
        }
        Ok(Labels { of_row, offsets, members, noise })
    }

    /// The label of row `i` (`Excluded` past the end).
    pub fn get(&self, i: usize) -> Label {
        match self.of_row.get(i) {
            Some(&EXCLUDED) | None => Label::Excluded,
            Some(&NOISE) => Label::Noise,
            Some(&c) => Label::Cluster(c),
        }
    }

    /// Rows labelled.
    pub fn len(&self) -> usize {
        self.of_row.len()
    }

    /// True when there are no rows.
    pub fn is_empty(&self) -> bool {
        self.of_row.is_empty()
    }

    /// Number of clusters.
    pub fn n_clusters(&self) -> usize {
        self.offsets.len().saturating_sub(1)
    }

    /// Rows of cluster `c`, ascending; empty for an unknown id.
    pub fn members(&self, c: u32) -> &[u32] {
        let c = c as usize;
        match (self.offsets.get(c), self.offsets.get(c + 1)) {
            (Some(&a), Some(&b)) => &self.members[a as usize..b as usize],
            _ => &[],
        }
    }

    /// Noise rows, ascending.
    pub fn noise(&self) -> &[u32] {
        &self.noise
    }
}
