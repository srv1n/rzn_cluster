#![doc = include_str!("../README.md")]
// Parts of the foundation that the next stories (k-means, kNN) call are not used yet.
#![allow(dead_code)]

mod compare;
mod control;
mod data;
mod describe;
mod error;
mod guard;
mod hdbscan;
mod keywords;
mod kmeans;
mod knn;
mod layout;
mod linalg;
mod place;
mod plan;
mod quality;
mod reduce;
mod rng;
mod segment;
mod topic_map;
mod tree;

pub use compare::{Stability, compare};
pub use control::{Control, Progress, Stage};
pub use data::{Label, Labels, Metric, Vectors};
pub use describe::{RepresentativeParams, representatives};
pub use error::{Error, Result};
pub use guard::{Degenerate, InputReport, Reason, ReasonCounts};
pub use hdbscan::{Clustering, CoreWeights, HdbscanParams, HdbscanPath, Selection, hdbscan};
pub use keywords::{Keyword, KeywordParams, TermDocs, TermIds, keywords};
pub use kmeans::{KMeansFit, KMeansParams, kmeans};
pub use knn::{KnnCodes, KnnGraph, KnnMethod, KnnParams, knn_graph};
pub use layout::{Layout, LayoutParams, Optimizer, layout};
pub use place::{
    Drift, HardReason, MODEL_FORMAT_VERSION, MapModel, ModelParams, ModelParts, ModelSetup, NOISE_NODE, PlaceParams,
    Placement, Staleness, StalenessThresholds, place, staleness,
};
pub use plan::{Budget, Hints, Machine, Plan, PlanLimits, PlanNote, calibrate, plan, total_ram};
pub use quality::Quality;
pub use reduce::{Reduced, Reduction, quantise, reduce};
pub use segment::{SegmentParams, segment};
pub use topic_map::{ClusterSpace, MapReport, Origin, TopicMap, TopicMapParams, topic_map};
pub use tree::{Centroids, MAX_TREE_CLUSTERS, Merge, TopicTree, centroids, topic_tree};
