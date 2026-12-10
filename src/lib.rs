//! Topic maps from embedding vectors, in pure Rust with no system libraries.
//!
//! The v1 rewrite is specified in `docs/SPEC-v1-fable.md` and lands story by story. Available so far:
//! [`Vectors`] with its input guards, [`Control`], the [`Error`] type, [`kmeans`], [`knn_graph`], [`compare`] and [`keywords`].

// Parts of the foundation that the next stories (k-means, kNN) call are not used yet.
#![allow(dead_code)]

mod compare;
mod control;
mod data;
mod error;
mod guard;
mod keywords;
mod kmeans;
mod knn;
mod linalg;
mod rng;

pub use compare::{Stability, compare};
pub use control::{Control, Progress, Stage};
pub use data::{Label, Labels, Metric, Vectors};
pub use error::{Error, Result};
pub use guard::{Degenerate, InputReport, Reason, ReasonCounts};
pub use keywords::{Keyword, KeywordParams, TermDocs, TermIds, keywords};
pub use kmeans::{KMeansFit, KMeansParams, kmeans};
pub use knn::{KnnGraph, KnnMethod, KnnParams, knn_graph};
