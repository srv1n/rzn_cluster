//! Speed and quality presets (S20, rulings R16 to R19).

/// How much time a build spends for how close its neighbour graph is to exact, and how long its layouts
/// run. A preset only fills in parameters: [`crate::KnnParams::preset`], [`crate::LayoutParams::preset`],
/// [`crate::TopicMapParams::preset`] and [`crate::PlanLimits::preset`]. Every value it sets can be changed
/// afterwards.
///
/// The recall targets are ruling R16's, for kNN recall at 15 against exact search; the measured recall
/// and time of each preset on public data are in `docs/BENCHMARKS.md`.
///
/// | | Draft (default) | Standard | Thorough |
/// |---|---|---|---|
/// | kNN recall target | 0.85 to 0.90 | 0.95 to 0.98 | 0.99 or more |
/// | Codes the kNN search compares (rows of 1,024 values or more; full rows below) | 1-bit | 1-bit | int8 (from 256 values) |
/// | 2-D map epochs above 10,000 rows | 80 | 200 | 200 |
/// | Clustering-space epochs above 10,000 rows (ruling R19a) | 125 | 200 | 200 |
/// | Spec 5.3 memory target (700 bytes per row + 0.5 GB) | kept | kept | may be exceeded (ruling R17) |
///
/// The default is `Draft` (ruling R16): a first look at a large dataset should be fast. Its clusters are
/// rougher: on the owner's data clusters stay inside the seed floor only at about 0.99 recall (eval E2,
/// `docs/SCALE.md`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum Quality {
    /// Fast first look. The default.
    #[default]
    Draft,
    /// Closer to exact neighbours, full-length layouts, within the memory target.
    Standard,
    /// Neighbours at 0.99 recall or more; may need more memory than the target. When the machine cannot
    /// fit it, the planner falls back to `Standard` and says so in its notes.
    Thorough,
}
