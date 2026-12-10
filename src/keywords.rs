//! Keywords per cluster by class TF-IDF over term ids (spec 2.8; Grootendorst 2022, the BERTopic formula).
//!
//! The score of term `t` in cluster `c` is `(count of t in c / tokens in c) * ln(1 + A / count of t overall)`,
//! with `A` the average token count per cluster. Noise and excluded rows are not a class and are not
//! counted. The input is term ids, one list per document: the caller's search engine already tokenises.
//! No cluster-by-term matrix is built: one total per term, then one reusable count array per thread that
//! is cleared through the list of terms the cluster touched.

use crate::data::Labels;
use crate::error::{Error, Result, invalid, try_vec};
use rayon::prelude::*;
use std::collections::HashMap;

/// Documents as term ids, borrowed: document `i` is `terms[offsets[i]..offsets[i + 1]]`.
#[derive(Debug, Clone, Copy)]
pub struct TermDocs<'a> {
    terms: &'a [u32],
    offsets: &'a [usize],
    vocab: usize,
}

impl<'a> TermDocs<'a> {
    /// Wraps a flat list of term ids and the document boundaries. `offsets` has one entry more than there
    /// are documents, starts at 0, never decreases and ends at `terms.len()`.
    ///
    /// ```
    /// use rzn_cluster::TermDocs;
    /// let docs = TermDocs::new(&[3, 1, 3, 0, 2], &[0, 3, 5]).unwrap();
    /// assert_eq!(docs.len(), 2);
    /// assert_eq!(docs.doc(1), &[0, 2]);
    /// ```
    pub fn new(terms: &'a [u32], offsets: &'a [usize]) -> Result<Self> {
        let ok = offsets.first() == Some(&0)
            && offsets.last() == Some(&terms.len())
            && offsets.windows(2).all(|w| w[0] <= w[1]);
        if !ok {
            return invalid("offsets", "must start at 0, never decrease and end at the number of terms");
        }
        let vocab = terms.iter().max().map_or(0, |&m| m as usize + 1);
        Ok(TermDocs { terms, offsets, vocab })
    }

    /// Number of documents.
    pub fn len(&self) -> usize {
        self.offsets.len() - 1
    }

    /// True when there are no documents.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The term ids of document `i` (empty past the end).
    pub fn doc(&self, i: usize) -> &'a [u32] {
        match (self.offsets.get(i), self.offsets.get(i + 1)) {
            (Some(&a), Some(&b)) => &self.terms[a..b],
            _ => &[],
        }
    }
}

/// Term ids made from text, for callers without their own tokeniser: lower-case, split on characters that
/// are not alphanumeric, drop the stop words. Ids are assigned in order of first appearance.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TermIds {
    terms: Vec<u32>,
    offsets: Vec<usize>,
    vocab: Vec<String>,
}

impl TermIds {
    /// Tokenises `docs`. `stop` words are compared in lower case.
    ///
    /// ```
    /// use rzn_cluster::TermIds;
    /// let t = TermIds::from_texts(&["The cat sat.", "the CAT ran"], &["the"]);
    /// assert_eq!(t.vocab(), &["cat", "sat", "ran"]);
    /// assert_eq!(t.docs().unwrap().doc(1), &[0, 2]);
    /// ```
    pub fn from_texts(docs: &[&str], stop: &[&str]) -> Self {
        let stop: Vec<String> = stop.iter().map(|s| s.to_lowercase()).collect();
        let mut ids: HashMap<String, u32> = HashMap::new(); // lookup only; ids follow first appearance
        let (mut terms, mut vocab) = (Vec::new(), Vec::new());
        let mut offsets = Vec::with_capacity(docs.len() + 1);
        offsets.push(0);
        for doc in docs {
            for word in doc.split(|c: char| !c.is_alphanumeric()).filter(|w| !w.is_empty()) {
                let word = word.to_lowercase();
                if stop.contains(&word) {
                    continue;
                }
                let next = vocab.len() as u32;
                let id = *ids.entry(word.clone()).or_insert(next);
                if id == next {
                    vocab.push(word);
                }
                terms.push(id);
            }
            offsets.push(terms.len());
        }
        TermIds { terms, offsets, vocab }
    }

    /// The words, indexed by term id.
    pub fn vocab(&self) -> &[String] {
        &self.vocab
    }

    /// The documents as [`TermDocs`].
    pub fn docs(&self) -> Result<TermDocs<'_>> {
        TermDocs::new(&self.terms, &self.offsets)
    }
}

/// Keyword parameters.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KeywordParams {
    /// Keywords returned per cluster (fewer when the cluster has fewer distinct terms). At least 1.
    pub top_k: usize,
}

impl Default for KeywordParams {
    fn default() -> Self {
        KeywordParams { top_k: 10 }
    }
}

/// One keyword of a cluster.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Keyword {
    /// The term id.
    pub term: u32,
    /// Its class TF-IDF score in the cluster.
    pub score: f32,
}

/// The top terms of every cluster, by class TF-IDF; entry `c` is cluster `c`, best first, ties to the
/// lower term id. A cluster with no tokens gets an empty list.
///
/// `docs` and `labels` must cover the same rows. Rows labelled noise or excluded are not counted.
///
/// ```
/// use rzn_cluster::{Label, Labels, TermDocs, KeywordParams, keywords};
/// let docs = TermDocs::new(&[0, 1, 0, 2, 3, 3, 4, 2], &[0, 2, 4, 6, 8]).unwrap();
/// let labels = Labels::from_labels(&[Label::Cluster(0), Label::Cluster(0), Label::Cluster(1), Label::Cluster(1)]).unwrap();
/// let k = keywords(&docs, &labels, &KeywordParams { top_k: 2 }).unwrap();
/// assert_eq!(k[0][0].term, 0); // 0 appears twice in cluster 0 and nowhere else
/// assert_eq!(k[1][0].term, 3);
/// ```
pub fn keywords(docs: &TermDocs, labels: &Labels, p: &KeywordParams) -> Result<Vec<Vec<Keyword>>> {
    let _span = tracing::info_span!("keywords", docs = docs.len(), clusters = labels.n_clusters()).entered();
    if p.top_k == 0 {
        return invalid("top_k", "must be at least 1");
    }
    if docs.len() != labels.len() {
        return Err(Error::LengthMismatch { expected: labels.len(), got: docs.len() });
    }
    let k = labels.n_clusters();
    if k == 0 {
        return Ok(Vec::new());
    }
    // Pass 1: total count of each term over all clusters, and tokens per cluster.
    let mut total = try_vec(docs.vocab, 0u64)?;
    let mut cluster_tokens = try_vec(k, 0u64)?;
    for (c, tokens) in cluster_tokens.iter_mut().enumerate() {
        for &row in labels.members(c as u32) {
            let d = docs.doc(row as usize);
            *tokens += d.len() as u64;
            for &t in d {
                total[t as usize] += 1;
            }
        }
    }
    let avg = cluster_tokens.iter().sum::<u64>() as f64 / k as f64;

    // Pass 2: per cluster, count its terms in the thread's array, score the touched terms, clear them.
    let (total, tokens) = (&total, &cluster_tokens);
    (0..k)
        .into_par_iter()
        .map_init(
            || try_vec(docs.vocab, 0u64).map(|counts| (counts, Vec::<u32>::new(), Vec::<(f64, u32)>::new())),
            |scratch, c| {
                let (counts, touched, items) = scratch.as_mut().map_err(|e| e.clone())?;
                if tokens[c] == 0 {
                    return Ok(Vec::new());
                }
                for &row in labels.members(c as u32) {
                    for &t in docs.doc(row as usize) {
                        let slot = &mut counts[t as usize];
                        if *slot == 0 {
                            touched.push(t);
                        }
                        *slot += 1;
                    }
                }
                items.clear();
                for &t in touched.iter() {
                    let tf = counts[t as usize] as f64 / tokens[c] as f64;
                    let idf = (1.0 + avg / total[t as usize] as f64).ln();
                    items.push((tf * idf, t));
                    counts[t as usize] = 0;
                }
                touched.clear();
                let order = |a: &(f64, u32), b: &(f64, u32)| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1));
                if items.len() > p.top_k {
                    items.select_nth_unstable_by(p.top_k - 1, order);
                    items.truncate(p.top_k);
                }
                items.sort_unstable_by(order);
                Ok(items.iter().map(|&(s, term)| Keyword { term, score: s as f32 }).collect())
            },
        )
        .collect()
}
