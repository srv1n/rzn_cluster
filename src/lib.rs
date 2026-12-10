//! Topic maps from embedding vectors, in pure Rust with no system libraries.
//!
//! The v1 rewrite is specified in `docs/SPEC-v1-fable.md` and lands story by story. Available so far:
//! [`Vectors`] with its input guards, [`Control`], the [`Error`] type, [`kmeans`] and [`knn_graph`] and [`segment`].

// Parts of the foundation that the next stories (k-means, kNN) call are not used yet.
#![allow(dead_code)]

mod control;
mod data;
mod error;
mod guard;
mod kmeans;
mod knn;
mod linalg;
mod rng;
mod segment;

pub use control::{Control, Progress, Stage};
pub use data::{Label, Labels, Metric, Vectors};
pub use error::{Error, Result};
pub use guard::{Degenerate, InputReport, Reason, ReasonCounts};
pub use kmeans::{KMeansFit, KMeansParams, kmeans};
pub use knn::{KnnGraph, KnnMethod, KnnParams, knn_graph};
pub use segment::{SegmentParams, segment};
