//! Topic maps from embedding vectors, in pure Rust with no system libraries.
//!
//! The v1 rewrite is specified in `docs/SPEC-v1-fable.md` and lands story by story. Available so far:
//! [`Vectors`] with its input guards, [`Control`], the [`Error`] type, and the steps:
//! [`kmeans`], [`knn_graph`], [`reduce`] (Matryoshka truncation), exact [`hdbscan`], [`segment`], [`compare`],
//! [`keywords`], [`layout`], and placing new rows on a fitted map with [`place`] and [`staleness`].

// Parts of the foundation that the next stories (k-means, kNN) call are not used yet.
#![allow(dead_code)]

mod compare;
mod control;
mod data;
mod error;
mod guard;
mod hdbscan;
mod keywords;
mod kmeans;
mod knn;
mod layout;
mod linalg;
mod place;
mod reduce;
mod rng;
mod segment;

pub use compare::{Stability, compare};
pub use control::{Control, Progress, Stage};
pub use data::{Label, Labels, Metric, Vectors};
pub use error::{Error, Result};
pub use guard::{Degenerate, InputReport, Reason, ReasonCounts};
pub use hdbscan::{Clustering, HdbscanParams, Selection, hdbscan};
pub use keywords::{Keyword, KeywordParams, TermDocs, TermIds, keywords};
pub use kmeans::{KMeansFit, KMeansParams, kmeans};
pub use knn::{KnnGraph, KnnMethod, KnnParams, knn_graph};
pub use reduce::{Reduced, Reduction, reduce};
pub use segment::{SegmentParams, segment};
pub use layout::{Layout, LayoutParams, Optimizer, layout};
pub use place::{
    Drift, HardReason, MapModel, ModelParams, ModelParts, ModelSetup, NOISE_NODE, PlaceParams, Placement, Staleness,
    StalenessThresholds, place, staleness,
};
