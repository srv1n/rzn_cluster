//! The one-call pipeline (spec 3, 2.13 and 2.14): plan, reduce, kNN graph, the 2-D map, the clustering
//! space, HDBSCAN, centroids, topic tree, representatives and the model; when the plan fits on a sample,
//! the other rows are placed on the fitted map with [`crate::place`].

use crate::control::{Control, Progress, Stage};
use crate::data::{EXCLUDED, Label, Labels, NOISE, Vectors};
use crate::describe::{RepresentativeParams, representatives};
use crate::error::{Error, Result, invalid, try_vec};
use crate::guard::{Degenerate, InputReport, Reason};
use crate::hdbscan::{Clustering, HdbscanParams, hdbscan};
use crate::knn::{KnnGraph, KnnMethod, KnnParams, knn_graph};
use crate::layout::{Layout, LayoutParams, curve, layout, layout_start};
use crate::place::{Drift, MODEL_FORMAT_VERSION, MapModel, ModelParams, ModelParts, PlaceParams, merged_report, place};
use crate::plan::{Budget, Hints, Machine, PLACE_CHUNK, Plan, PlanLimits, calibrate, plan};
use crate::quality::Quality;
use crate::reduce::{self, Reduction, reduce};
use crate::rng::{Rng, mix};
use crate::tree::{TopicTree, centroids, topic_tree};
use std::sync::Mutex;

/// Where HDBSCAN runs (spec 2.6, question 9.2).
#[derive(Debug, Clone, PartialEq)]
pub enum ClusterSpace {
    /// A second layout of the same kNN graph with these parameters. The default: 5 dimensions,
    /// `min_dist` 0 (BERTopic's published defaults; measured best in S7).
    Layout(LayoutParams),
    /// The 2-D map itself.
    Map,
}

impl Default for ClusterSpace {
    /// [`ClusterSpace::preset`] of [`Quality::Draft`].
    fn default() -> Self {
        ClusterSpace::preset(Quality::Draft)
    }
}

impl ClusterSpace {
    /// A 5-D layout with `min_dist` 0 and, above 10,000 rows, 200 epochs in every preset (ruling R19a):
    /// `Draft`'s 80 epochs are for the 2-D map only. At 80 epochs the clustering space of 200,000 arXiv rows
    /// collapsed to 2 clusters with no noise, at 125 it still did with one seed in three, and at 150 one
    /// cluster held a large share of the rows; the cause is a flip in excess-of-mass selection (S20,
    /// `docs/ALGORITHMS.md`).
    pub fn preset(q: Quality) -> ClusterSpace {
        ClusterSpace::Layout(LayoutParams {
            dim: 5,
            min_dist: 0.0,
            large_epochs: space_epochs(q),
            ..LayoutParams::preset(q)
        })
    }
}

/// The clustering space's layout epochs above 10,000 rows in a preset (ruling R19a): 200 in each.
pub(crate) fn space_epochs(_q: Quality) -> usize {
    200
}

/// Parameters of [`topic_map`].
///
/// `TopicMapParams::default()` is [`TopicMapParams::preset`] of [`Quality::Draft`] (ruling R16). Start
/// from another preset and change any field: `TopicMapParams { embedder: "m".into(),
/// ..TopicMapParams::preset(Quality::Standard) }`.
#[derive(Debug, Clone, PartialEq)]
pub struct TopicMapParams<'g> {
    /// The kNN graph: `k`, `dup_eps`, cells, refinement, pool, codes and re-rank depth. The method,
    /// `probes` and the exact threshold come from the plan, and so do `codes`, `pool` and `rerank` when
    /// a `Thorough` plan falls back to `Standard` (ruling R17).
    pub knn: KnnParams,
    /// The map (2-D by default).
    pub map: LayoutParams,
    /// Skip laying out the map (ruling R19; off in every preset): `map` is then only its start (the top
    /// principal components of the rows, scaled), which costs a small part of the layout's time. Clusters,
    /// tree and representatives do not change. Needs the clustering space to be a layout of its own.
    pub skip_map: bool,
    /// Where HDBSCAN runs.
    pub cluster_space: ClusterSpace,
    /// HDBSCAN. Its `path` comes from the plan (rule 7). Unset `min_cluster_size` and `min_samples` scale
    /// with the fitted rows (ruling R12, [`HdbscanParams::resolve`]); values you set are used as they are.
    pub hdbscan: HdbscanParams,
    /// The guard against one cluster taking most of the rows (ruling R21): when `hdbscan.max_cluster_size`
    /// is unset, it becomes this share of the clustered rows (their total weight), rounded up, so excess of
    /// mass replaces any larger cluster by the best clusters inside it. 0.2 in every preset; `None` turns
    /// the guard off.
    pub max_cluster_share: Option<f64>,
    /// Node counts of the tree levels above the clusters, most first.
    pub level_sizes: Vec<usize>,
    /// Representatives per cluster.
    pub representatives: RepresentativeParams,
    /// How rows are placed when the plan fits on a sample.
    pub place: PlaceParams,
    /// The caller's name for the embedding model, stored in the model for [`crate::staleness`].
    pub embedder: String,
    /// A plan to follow; `None` runs [`plan`] for the machine.
    pub plan: Option<Plan>,
    /// The machine to plan for; `None` measures it ([`Machine::detect`]).
    pub machine: Option<Machine>,
    /// A cap on the RAM a run may use; the lower of it and the machine's RAM wins (ruling R3).
    pub ram_cap: Option<u64>,
    /// Time budget. With one, an unmeasured kernel rate is measured first ([`calibrate`]), so the plan may
    /// then depend on timing; pass a [`Plan`] or a [`Machine`] with `kernel_gflops` for repeatable plans.
    pub budget: Budget,
    /// Matryoshka sizes and the planner's thresholds.
    pub hints: Hints,
    /// The caller's own kNN graph of `v` (built by [`crate::knn_graph`] or [`KnnGraph::from_parts`]):
    /// no kNN step, no reduction, no sampling.
    pub neighbors: Option<&'g KnnGraph>,
}

impl Default for TopicMapParams<'_> {
    /// [`TopicMapParams::preset`] of [`Quality::Draft`], the default preset (ruling R16).
    fn default() -> Self {
        TopicMapParams::preset(Quality::Draft)
    }
}

impl TopicMapParams<'_> {
    /// Every setting a preset controls (rulings R16 to R19): the kNN graph ([`KnnParams::preset`]), the
    /// map and the clustering space's epochs ([`LayoutParams::preset`]) and the planner's view of both
    /// ([`PlanLimits::preset`]); the rest is the same in every preset. Change any field afterwards.
    ///
    /// ```
    /// use rzn_cluster::{KnnCodes, Quality, TopicMapParams};
    /// let p = TopicMapParams::preset(Quality::Thorough);
    /// assert_eq!(p.knn.codes, KnnCodes::Int8);
    /// assert_eq!(p.map.large_epochs, 200);
    /// assert_eq!(TopicMapParams::default().map.large_epochs, 80); // Draft
    /// ```
    pub fn preset(q: Quality) -> Self {
        TopicMapParams {
            knn: KnnParams::preset(q),
            map: LayoutParams::preset(q),
            skip_map: false,
            cluster_space: ClusterSpace::preset(q),
            hdbscan: HdbscanParams::default(),
            max_cluster_share: MAX_CLUSTER_SHARE,
            level_sizes: vec![50, 10],
            representatives: RepresentativeParams::default(),
            place: PlaceParams::default(),
            embedder: String::new(),
            plan: None,
            machine: None,
            ram_cap: None,
            budget: Budget::default(),
            hints: Hints { limits: PlanLimits::preset(q), ..Hints::default() },
            neighbors: None,
        }
    }
}

/// How a row got its place on the map.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Origin {
    /// In the fit.
    Fitted,
    /// Placed on the fitted map ([`crate::place`]).
    Placed,
    /// Excluded by the input guards (no coordinates, `Label::Excluded`).
    Excluded,
}

/// What [`topic_map`] did.
#[derive(Debug, Clone, PartialEq)]
pub struct MapReport {
    /// The input guards' report, with rows excluded after the reduction added (original reasons kept) and
    /// `degenerate` set when the kept rows cannot make a map.
    pub input: InputReport,
    /// The plan followed, with its notes.
    pub plan: Plan,
    /// Per input row: fitted, placed or excluded.
    pub origin: Vec<Origin>,
    /// Drift counts of the rows placed during the build (all zero without sampling).
    pub drift: Drift,
}

/// Everything [`topic_map`] produces, one entry per input row where it is per row.
#[derive(Debug, Clone, PartialEq)]
pub struct TopicMap {
    /// What [`crate::place`] needs to put new rows on this map. Its fitted vectors are the working
    /// vectors of the rows marked [`Origin::Fitted`], in row order: `v` itself without a reduction or
    /// sampling, else those rows of `v` reduced by [`crate::reduce`] with the plan's reduction (for
    /// [`Reduction::Int8`], [`crate::quantise`] with [`MapModel::int8_scales`] gives the same codes).
    pub model: MapModel,
    /// The 2-D map; excluded rows are NaN.
    pub map: Layout,
    /// Labels, strengths and persistence. Cluster ids run in the order of each cluster's smallest fitted
    /// row (with sampling, placed rows may come before it).
    pub clustering: Clustering,
    /// The topic tree over the clusters; empty when there is no cluster.
    pub tree: TopicTree,
    /// Representative rows per cluster, in label order.
    pub representatives: Vec<Vec<u32>>,
    /// The input report, the plan and each row's origin.
    pub report: MapReport,
}

/// Per stage: progress reports of repeated runs of one stage add up, so `done` never decreases.
struct Relay<'a> {
    inner: &'a (dyn Fn(Progress) + Sync),
    state: Mutex<Vec<(Stage, u64, u64, u64)>>,
}

impl Relay<'_> {
    fn forward(&self, p: Progress) {
        let mut s = match self.state.lock() {
            Ok(g) => g,
            Err(e) => e.into_inner(),
        };
        let i = match s.iter().position(|e| e.0 == p.stage) {
            Some(i) => i,
            None => {
                s.push((p.stage, 0, 0, 0));
                s.len() - 1
            }
        };
        let (_, base, done, total) = &mut s[i];
        if p.done < *done {
            // A new run of the stage: count the previous one as complete.
            *base += (*total).max(*done);
        }
        *done = p.done;
        *total = p.total;
        (self.inner)(Progress { stage: p.stage, done: *base + p.done, total: *base + p.total });
    }
}

fn validate(v: &Vectors, p: &TopicMapParams) -> Result<()> {
    if p.knn.k == 0 {
        return invalid("knn.k", "must be at least 1");
    }
    if p.knn.cells == Some(0) {
        return invalid("knn.cells", "must be at least 1");
    }
    if !(p.knn.cell_factor > 0.0 && p.knn.cell_factor.is_finite()) {
        return invalid("knn.cell_factor", "must be finite and above 0");
    }
    if !(p.knn.dup_eps >= 0.0 && p.knn.dup_eps.is_finite()) {
        return invalid("knn.dup_eps", "must be finite and at least 0");
    }
    p.map.validate()?;
    if p.skip_map && p.cluster_space == ClusterSpace::Map {
        return invalid("skip_map", "needs a clustering space of its own (ClusterSpace::Layout), not the map");
    }
    if let ClusterSpace::Layout(lp) = &p.cluster_space {
        lp.validate()?;
    }
    if p.hdbscan.min_cluster_size.is_some_and(|m| m < 2) {
        return invalid("hdbscan.min_cluster_size", "must be at least 2");
    }
    if p.hdbscan.min_samples == Some(0) {
        return invalid("hdbscan.min_samples", "must be at least 1");
    }
    if p.max_cluster_share.is_some_and(|s| !(s > 0.0 && s <= 1.0)) {
        return invalid("max_cluster_share", "must be in (0, 1]");
    }
    for (i, &s) in p.level_sizes.iter().enumerate() {
        if s == 0 || (i > 0 && s >= p.level_sizes[i - 1]) {
            return invalid("level_sizes", "must be at least 1 and strictly decreasing");
        }
    }
    if !(p.representatives.diversity.is_finite() && (0.0..=1.0).contains(&p.representatives.diversity)) {
        return invalid("representatives.diversity", "must be between 0 and 1");
    }
    if !(0.0..=1.0).contains(&p.place.far_quantile) {
        return invalid("place.far_quantile", "must be between 0 and 1");
    }
    if let Some(pl) = &p.plan {
        if let Reduction::Truncate(m) = pl.reduction {
            if m == 0 || m > v.dim() {
                return invalid("plan.reduction", format!("Truncate({m}) needs 1 <= m <= {}", v.dim()));
            }
        }
        if pl.fit_rows == 0 && !v.is_empty() {
            return invalid("plan.fit_rows", "must be at least 1");
        }
    }
    Ok(())
}

/// Builds the whole topic map of `v` in one call (spec 3).
///
/// Bad rows never fail the call: they are excluded and reported, and get NaN coordinates and
/// `Label::Excluded`. When fewer than `k + 1` distinct rows are kept (spec 2.11, degenerate input), every
/// kept row is `Noise` at (0, 0), the tree is empty and `report.input.degenerate` says why. Fails on
/// invalid parameters ([`Error::InvalidParam`]), when the machine's RAM cannot be measured and no cap is
/// given, on allocation failure, above [`crate::MAX_TREE_CLUSTERS`] clusters, and with
/// [`Error::Cancelled`]. The same input, parameters, plan and seed give the same bytes at any thread count.
///
/// Progress: a stage that runs more than once (the two layouts, for example) reports cumulative counts,
/// so its total grows when the next run starts; `done` never decreases.
///
/// ```
/// use rzn_cluster::{topic_map, Control, Label, Metric, TopicMapParams, Vectors};
/// let mut data = Vec::new();
/// for i in 0..120 {
///     let (c, t) = ((i % 3) as f32 * 20.0, (i / 3) as f32 * 0.05);
///     data.extend_from_slice(&[c + t, c - t, 1.0 + t * 0.5]);
/// }
/// let v = Vectors::new(&data, 3, Metric::Euclidean).unwrap();
/// let p = TopicMapParams { ram_cap: Some(4 << 30), ..Default::default() };
/// let tm = topic_map(&v, &p, &Control::default()).unwrap();
/// assert_eq!(tm.map.len(), 120);
/// assert_eq!(tm.clustering.labels.n_clusters(), 3);
/// assert_eq!(tm.representatives.len(), 3);
/// ```
pub fn topic_map(v: &Vectors, p: &TopicMapParams, c: &Control) -> Result<TopicMap> {
    validate(v, p)?;
    c.check()?;
    let (n, d) = (v.len(), v.dim());
    let _span = tracing::info_span!("topic_map", n, d, k = p.knn.k).entered();
    let start = std::time::Instant::now();
    let plan = match &p.plan {
        Some(pl) => pl.clone(),
        None => {
            let mut machine = match p.machine {
                Some(m) => m,
                None => Machine::detect(p.ram_cap)?,
            };
            if let Some(cap) = p.ram_cap {
                machine.ram_bytes = machine.ram_bytes.min(cap);
            }
            if p.budget.seconds.is_some() && machine.kernel_gflops <= 0.0 {
                machine.kernel_gflops = calibrate();
            }
            let mut hints = p.hints.clone();
            hints.has_neighbors |= p.neighbors.is_some();
            hints.limits.k = p.knn.k;
            hints.limits.pool = p.knn.pool;
            hints.limits.bits_pool = p.knn.bits_pool;
            hints.limits.codes = p.knn.codes;
            hints.limits.rerank = p.knn.rerank;
            hints.limits.bits_min_dim = p.knn.bits_min_dim;
            hints.limits.code_dims = p.knn.code_dims;
            hints.limits.large_epochs = p.map.large_epochs;
            hints.limits.space_epochs = match &p.cluster_space {
                ClusterSpace::Layout(l) => l.large_epochs,
                ClusterSpace::Map => 0,
            };
            hints.limits.layouts = if p.skip_map { 1 } else { 2 };
            plan(n, d, &machine, &p.budget, &hints)
        }
    };
    let free_rows = n - v.report().excluded.len();
    let sampled = plan.fit_rows < free_rows;
    if p.neighbors.is_some() && (sampled || plan.reduction != Reduction::None) {
        return invalid("plan", "a supplied kNN graph needs a plan without reduction or sampling");
    }

    let relay = c.progress.map(|inner| Relay { inner, state: Mutex::new(Vec::new()) });
    let forward = |pr: Progress| {
        if let Some(r) = &relay {
            r.forward(pr);
        }
    };
    let rc = Control { seed: c.seed, cancel: c.cancel, progress: relay.as_ref().map(|_| &forward as _) };

    // The fitted vectors: all rows (reduced or copied when the plan says so), or a sample.
    let reduced = if !sampled && (plan.working_copy || plan.reduction != Reduction::None) {
        Some(reduce(v, &plan.reduction, &rc)?)
    } else {
        None
    };
    let sample = if sampled { draw_sample(v, plan.fit_rows, c.seed)? } else { Vec::new() };
    let sample_buf = if sampled { gather(v, &sample, plan.reduction, &rc)? } else { Work::F32(Vec::new()) };
    let owned;
    let fit_v: &Vectors = match (&reduced, sampled) {
        (Some(r), _) => {
            owned = r.vectors()?;
            &owned
        }
        (None, true) => {
            owned = match &sample_buf {
                Work::F32(buf) => {
                    let m = if let Reduction::Truncate(m) = plan.reduction { m } else { d };
                    Vectors::new(buf, m, v.metric())?
                }
                Work::Int8 { codes, scales } => Vectors::from_int8(codes, scales, v.metric())?,
            };
            &owned
        }
        (None, false) => v,
    };
    let fit_of = |j: usize| if sampled { sample[j] as usize } else { j };

    let need = p.knn.k.saturating_add(1);
    let got = fit_v.n_nodes();
    let fit = if got < need { None } else { Some(fit(fit_v, d, &plan, p, &rc)) };
    let fit = match fit {
        None => None,
        Some(Err(Error::TooFewPoints { .. })) => None,
        Some(r) => Some(r?),
    };
    let Some(fit) = fit else {
        let reason = match got {
            0 => Degenerate::NoRows,
            1 => Degenerate::SinglePoint,
            _ => Degenerate::TooFewRows { need: need.min(u32::MAX as usize) as u32, got: got as u32 },
        };
        return degenerate(v, fit_v, &fit_of, p, plan, reason);
    };

    let mut extra: Vec<(u32, Reason)> = Vec::new();
    let mut drift = Drift::default();
    let out = if !sampled {
        let input = match &reduced {
            Some(_) => merged_report(v.report(), fit_v.report()),
            None => v.report().clone(),
        };
        let origin = (0..n).map(|r| if fit_v.kept_index(r).is_some() { Origin::Fitted } else { Origin::Excluded });
        let report = MapReport { input, plan, origin: origin.collect(), drift };
        TopicMap {
            model: fit.model,
            map: fit.map,
            clustering: fit.clustering,
            tree: fit.tree,
            representatives: fit.representatives,
            report,
        }
    } else {
        let dim = fit.map.dim;
        let mut coords =
            try_vec(n.checked_mul(dim).ok_or(Error::TooLarge { what: "map", limit: usize::MAX, got: n })?, f32::NAN)?;
        let mut of_row = try_vec(n, EXCLUDED)?;
        let mut strength = try_vec(n, 0f32)?;
        let mut origin = vec![Origin::Excluded; n];
        let mut in_sample = try_vec(n, false)?;
        for (j, &r) in sample.iter().enumerate() {
            let r = r as usize;
            in_sample[r] = true;
            match fit.map.get(j) {
                Some(xy) => {
                    coords[r * dim..(r + 1) * dim].copy_from_slice(xy);
                    of_row[r] = raw(fit.clustering.labels.get(j));
                    strength[r] = fit.clustering.strength[j];
                    origin[r] = Origin::Fitted;
                }
                None => extra.push((r as u32, reason_of(fit_v.report(), j))),
            }
        }
        // Place the other rows in chunks, in row order; a placement depends on its row alone.
        let rest: Vec<u32> = (0..n).filter(|&r| !in_sample[r] && v.kept_index(r).is_some()).map(|r| r as u32).collect();
        let _ps = tracing::info_span!("place_rest", rows = rest.len(), fitted = sample.len()).entered();
        let tracker = rc.tracker(Stage::Place, rest.len() as u64);
        let quiet = Control { progress: None, ..*c };
        let (mut buf, mut row) = (Vec::new(), Vec::new());
        for chunk in rest.chunks(PLACE_CHUNK) {
            rc.check()?;
            buf.clear();
            for &r in chunk {
                buf.extend_from_slice(v.row_values(r as usize, &mut row));
            }
            let nv = Vectors::new(&buf, d, v.metric())?;
            let pl = place(&fit.model, fit_v, &nv, &p.place, &quiet)?;
            for (t, &r) in chunk.iter().enumerate() {
                let r = r as usize;
                match pl.map.get(t) {
                    Some(xy) => {
                        coords[r * dim..(r + 1) * dim].copy_from_slice(xy);
                        of_row[r] = raw(pl.labels.get(t));
                        strength[r] = pl.strength[t];
                        origin[r] = Origin::Placed;
                    }
                    None => extra.push((r as u32, reason_of(&pl.report, t))),
                }
            }
            drift.merge(&pl.drift);
            tracker.step(chunk.len() as u64)?;
        }
        tracker.finish();
        let clustering = Clustering {
            labels: Labels::from_of_row(of_row, fit.clustering.labels.n_clusters())?,
            strength,
            persistence: fit.clustering.persistence,
            spanning_tree_weight: fit.clustering.spanning_tree_weight,
        };
        let representatives = fit
            .representatives
            .into_iter()
            .map(|list| list.into_iter().map(|j| sample[j as usize]).collect())
            .collect();
        let input = with_exclusions(v.report(), &mut extra);
        let report = MapReport { input, plan, origin, drift };
        TopicMap { model: fit.model, map: Layout { dim, coords }, clustering, tree: fit.tree, representatives, report }
    };
    tracing::info!(
        n,
        fitted = out.model.fit_rows(),
        clusters = out.clustering.labels.n_clusters(),
        noise = out.clustering.labels.noise().len(),
        elapsed_ms = start.elapsed().as_millis() as u64,
        "topic_map"
    );
    Ok(out)
}

/// The fit's results, indexed by the rows of the fitted vectors.
struct Fit {
    model: MapModel,
    map: Layout,
    clustering: Clustering,
    tree: TopicTree,
    representatives: Vec<Vec<u32>>,
}

fn fit(fv: &Vectors, input_dim: usize, plan: &Plan, p: &TopicMapParams, c: &Control) -> Result<Fit> {
    let graph_owned;
    let graph: &KnnGraph = match p.neighbors {
        Some(g) => g,
        None => {
            let kp = KnnParams {
                method: plan.knn.unwrap_or(KnnMethod::Auto),
                probes: plan.probes,
                exact_below: p.hints.limits.exact_below,
                codes: plan.codes,
                pool: plan.pool,
                bits_pool: plan.pool,
                rerank: plan.rerank,
                ..p.knn.clone()
            };
            graph_owned = knn_graph(fv, &kp, c)?;
            &graph_owned
        }
    };
    let map = if p.skip_map { layout_start(fv, graph, &p.map, c)? } else { layout(fv, graph, &p.map, c)? };
    let clustering = cluster(fv, graph, &map, plan, p, c)?;
    let (tree, reps) = if clustering.labels.n_clusters() > 0 {
        let cent = centroids(fv, &clustering.labels)?;
        let tree = topic_tree(&cent, &p.level_sizes)?;
        (tree, representatives(fv, &clustering.labels, &p.representatives, c)?)
    } else {
        (TopicTree::default(), Vec::new())
    };
    let parents = (0..tree.n_levels().saturating_sub(1)).map(|l| tree.parents(l).to_vec()).collect();
    let mp = ModelParams {
        layout: p.map.clone(),
        reduction: plan.reduction,
        input_dim: Some(input_dim),
        embedder: p.embedder.clone(),
        dup_eps: p.knn.dup_eps,
        tree: parents,
    };
    let model = MapModel::new(fv, graph, &map, &clustering.labels, &clustering.strength, &mp, c)?;
    Ok(Fit { model, map, clustering, tree, representatives: reps })
}

/// Default [`TopicMapParams::max_cluster_share`] in every preset (ruling R21): no cluster above half of the
/// rows. On arXiv 200k every share from 5% to 50% ends the collapse to 2 clusters (R19a) at every seed and epoch
/// count tried, and 20% (the largest share measured on every set) changed no run of DBpedia 1M, the 163k parenting
/// questions or arXiv samples of 20k and 5k; the largest cluster in any healthy run was 12.4% (`docs/BENCHMARKS.md`,
/// S21). Half, not less, because a small share also forbids real
/// topics on small inputs with few of them: at 20%, three equal groups of 30 rows each (the README example)
/// gave no cluster at all, since each is a third of the rows and has nothing inside it to split into.
pub(crate) const MAX_CLUSTER_SHARE: Option<f64> = Some(0.5);

/// HDBSCAN on the clustering space: the one call of [`hdbscan`] in the pipeline.
fn cluster(
    fv: &Vectors,
    g: &KnnGraph,
    map: &Layout,
    plan: &Plan,
    p: &TopicMapParams,
    c: &Control,
) -> Result<Clustering> {
    let space_owned;
    let space = match &p.cluster_space {
        ClusterSpace::Map => map,
        ClusterSpace::Layout(lp) => {
            let lc = Control { seed: mix(c.seed ^ 0x5eed_c105_7e25), ..*c };
            space_owned = layout(fv, g, lp, &lc)?;
            &space_owned
        }
    };
    let points = space.as_vectors()?;
    let mut hp =
        HdbscanParams { path: plan.hdbscan, exact_below: p.hints.limits.hdbscan_exact_below, ..p.hdbscan.clone() };
    if let (None, Some(share)) = (hp.max_cluster_size, p.max_cluster_share) {
        let rows: u64 = points.weights().iter().map(|&w| u64::from(w)).sum();
        hp.max_cluster_size = Some(((rows as f64 * share).ceil() as usize).max(1));
    }
    match hdbscan(&points, &hp, c) {
        // Too little weight for `min_samples` or `min_cluster_size`: no cluster can form.
        Err(Error::TooFewPoints { .. }) => {
            let of_row = (0..points.len()).map(|r| if points.kept_index(r).is_some() { NOISE } else { EXCLUDED });
            Ok(Clustering {
                labels: Labels::from_of_row(of_row.collect(), 0)?,
                strength: try_vec(points.len(), 0f32)?,
                persistence: Vec::new(),
                spanning_tree_weight: 0.0,
            })
        }
        r => r,
    }
}

fn raw(l: Label) -> u32 {
    match l {
        Label::Cluster(c) => c,
        Label::Noise => NOISE,
        Label::Excluded => EXCLUDED,
    }
}

/// The reason row `i` of the vectors behind `report` was excluded.
fn reason_of(report: &InputReport, i: usize) -> Reason {
    match report.excluded.binary_search_by_key(&(i as u32), |e| e.0) {
        Ok(t) => report.excluded[t].1,
        Err(_) => Reason::NonFinite,
    }
}

/// `report` with the rows of `extra` added to the excluded rows.
fn with_exclusions(report: &InputReport, extra: &mut [(u32, Reason)]) -> InputReport {
    let mut out = report.clone();
    if extra.is_empty() {
        return out;
    }
    extra.sort_unstable_by_key(|e| e.0);
    for &(_, r) in extra.iter() {
        out.counts.add(r);
    }
    out.excluded.extend_from_slice(extra);
    out.excluded.sort_unstable_by_key(|e| e.0);
    out.kept = out.kept.saturating_sub(extra.len() as u32);
    out
}

/// `want` rows drawn without replacement from the rows the guards kept or collapsed (not excluded), by a
/// seeded partial Fisher-Yates shuffle; ascending.
fn draw_sample(v: &Vectors, want: usize, seed: u64) -> Result<Vec<u32>> {
    let mut rows = Vec::new();
    rows.try_reserve_exact(v.len()).map_err(|_| Error::Alloc { bytes: v.len() * 4 })?;
    rows.extend((0..v.len()).filter(|&r| v.kept_index(r).is_some()).map(|r| r as u32));
    let want = want.min(rows.len());
    let mut rng = Rng::stream(seed, Stage::Place.id(), u64::MAX);
    for i in 0..want {
        let j = i + rng.below((rows.len() - i) as u64) as usize;
        rows.swap(i, j);
    }
    rows.truncate(want);
    rows.sort_unstable();
    Ok(rows)
}

/// A sample's working vectors.
enum Work {
    F32(Vec<f32>),
    /// An int8 working copy with the scales measured on the sample.
    Int8 {
        codes: Vec<i8>,
        scales: Vec<f32>,
    },
}

/// The working vectors of `rows`: their values, reduced by `r` exactly as [`crate::place`] reduces new rows
/// (for int8: scales measured on these rows, then every row quantised with them).
fn gather(v: &Vectors, rows: &[u32], r: Reduction, c: &Control) -> Result<Work> {
    let d = v.dim();
    if r == Reduction::Int8 {
        let _span = tracing::info_span!("sample", rows = rows.len(), d, int8 = true).entered();
        let tracker = c.tracker(Stage::Reduce, 2 * rows.len() as u64);
        let scales = reduce::int8_scales(v, Some(rows), &tracker, c)?;
        let codes = reduce::quantise_rows(v, Some(rows), &scales, &tracker, c)?;
        tracker.finish();
        return Ok(Work::Int8 { codes, scales });
    }
    let m = if let Reduction::Truncate(m) = r { m } else { d };
    let _span = tracing::info_span!("sample", rows = rows.len(), d, m).entered();
    let mut out = try_vec(0, 0f32)?;
    out.try_reserve_exact(rows.len() * m).map_err(|_| Error::Alloc { bytes: rows.len() * m * 4 })?;
    let tracker = c.tracker(Stage::Reduce, rows.len() as u64);
    let quiet = Control { progress: None, ..*c };
    let (mut buf, mut one) = (Vec::new(), Vec::new());
    for chunk in rows.chunks(PLACE_CHUNK) {
        c.check()?;
        buf.clear();
        for &row in chunk {
            buf.extend_from_slice(v.row_values(row as usize, &mut one));
        }
        match r {
            Reduction::None | Reduction::Int8 => out.extend_from_slice(&buf),
            Reduction::Truncate(_) => {
                let cv = Vectors::new(&buf, d, v.metric())?;
                out.extend_from_slice(reduce(&cv, &r, &quiet)?.as_slice());
            }
        }
        tracker.step(chunk.len() as u64)?;
    }
    tracker.finish();
    Ok(Work::F32(out))
}

/// The degenerate result: every kept row `Noise` at the origin, excluded rows NaN, an empty tree, and a
/// model with no fitted node (it places every new row as noise at the origin).
fn degenerate(
    v: &Vectors,
    fv: &Vectors,
    fit_of: &dyn Fn(usize) -> usize,
    p: &TopicMapParams,
    plan: Plan,
    reason: Degenerate,
) -> Result<TopicMap> {
    let n = v.len();
    let dim = p.map.dim;
    tracing::info!(n, ?reason, "topic_map: degenerate input");
    let mut coords =
        try_vec(n.checked_mul(dim).ok_or(Error::TooLarge { what: "map", limit: usize::MAX, got: n })?, f32::NAN)?;
    let mut of_row = try_vec(n, EXCLUDED)?;
    let mut origin = vec![Origin::Excluded; n];
    let mut extra = Vec::new();
    let mut in_fit = try_vec(n, false)?;
    for j in 0..fv.len() {
        let r = fit_of(j);
        in_fit[r] = true;
        if fv.kept_index(j).is_some() {
            coords[r * dim..(r + 1) * dim].fill(0.0);
            of_row[r] = NOISE;
            origin[r] = Origin::Fitted;
        } else if v.kept_index(r).is_some() {
            extra.push((r as u32, reason_of(fv.report(), j)));
        }
    }
    // Rows outside a (tiny) sample: noise at the origin, as the model would place them.
    for r in 0..n {
        if !in_fit[r] && v.kept_index(r).is_some() {
            coords[r * dim..(r + 1) * dim].fill(0.0);
            of_row[r] = NOISE;
            origin[r] = Origin::Placed;
        }
    }
    let curve = curve::fit(p.map.min_dist, p.map.spread);
    let parts = ModelParts {
        version: MODEL_FORMAT_VERSION,
        embedder: p.embedder.clone(),
        metric: v.metric(),
        input_dim: v.dim(),
        reduction: plan.reduction,
        int8_scales: fv.int8_scales().map(<[f32]>::to_vec).unwrap_or_default(),
        fitted_rows: fv.len(),
        node_rows: Vec::new(),
        node_weights: Vec::new(),
        cell_of: Vec::new(),
        centroids: Vec::new(),
        map_dim: dim,
        coords: Vec::new(),
        labels: Vec::new(),
        n_clusters: 0,
        strength: Vec::new(),
        nn_distance: Vec::new(),
        tree: Vec::new(),
        k: p.knn.k,
        global_mean: 0.0,
        dup_eps: p.knn.dup_eps,
        curve_a: curve.a,
        curve_b: curve.b,
        epochs: p.map.epochs_for(0),
        learning_rate: p.map.learning_rate,
        repulsion: p.map.repulsion,
        negative_samples: p.map.negative_samples,
        optimizer: p.map.optimizer,
    };
    let model = MapModel::from_parts(parts)?;
    let mut input = with_exclusions(v.report(), &mut extra);
    input.degenerate = Some(reason);
    let clustering = Clustering {
        labels: Labels::from_of_row(of_row, 0)?,
        strength: try_vec(n, 0f32)?,
        persistence: Vec::new(),
        spanning_tree_weight: 0.0,
    };
    Ok(TopicMap {
        model,
        map: Layout { dim, coords },
        clustering,
        tree: TopicTree::default(),
        representatives: Vec::new(),
        report: MapReport { input, plan, origin, drift: Drift::default() },
    })
}
