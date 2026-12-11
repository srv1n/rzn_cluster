# Topic maps: using the engine

This crate turns embedding vectors into a topic map. You supply the vectors (and, for keywords, term ids); it never
embeds text and never labels topics with a language model. This guide is for the program that calls it: a search engine
indexing documents day by day, or a one-off analysis.

## The eight steps

`topic_map` runs all of this in one call; each step is also a public function if you want to run it yourself.

1. **Guards** (`Vectors::new`): rows with NaN or infinity, zero or constant vectors (cosine) are excluded and reported;
   exact duplicates are collapsed with a weight. Nothing here fails the run; a wrong buffer length is `Error::Shape`.
2. **Plan** (`plan`): from n, d, the machine's RAM and cores and your time budget, decides the reduction, the kNN
   method, how many rows to fit and the HDBSCAN path. Every decision is a note in the report.
3. **Reduce** (`reduce`): only when the plan needs it. First the int8 working copy (a quarter of the memory, inside
   the seed floor in eval E1), then Matryoshka truncation to a size you declared in `Hints::matryoshka_dims`, not
   below 512 (ruling R9; see `docs/SCALE.md`).
4. **kNN graph** (`knn_graph`): exact up to 30,000 rows, partitioned above.
5. **Layout** (`layout`): a 2-D map for display, and a 5-D layout of the same graph as the space HDBSCAN runs in.
6. **HDBSCAN** (`hdbscan`): clusters, membership strength and persistence. Rows in no cluster are `Label::Noise`.
7. **Tree and representatives** (`centroids`, `topic_tree`, `representatives`): the Ward tree over the clusters (by
   default 50 groups and 10 categories above them) and the five most typical, varied rows of each cluster.
8. **Model** (`MapModel`): everything `place` needs to put new rows on this map.

Keywords (`keywords`) and topic segments (`segment`) are separate calls: keywords take term ids per row and the
labels; segments take one transcript's passage vectors, in order.

## Reading the result

`TopicMap` has one entry per input row where it is per row: `map` (2-D coordinates; NaN and `Layout::get` is `None` for
excluded rows), `clustering.labels` (`Label::Cluster(id)`, `Noise`, `Excluded`), `clustering.strength`, `tree`,
`representatives`, `model` and `report`. The report holds the input report (counts per exclusion reason, which rows
were collapsed onto which), the plan with its notes, and `Origin::{Fitted, Placed, Excluded}` per row.

Check `report.input` first. If many rows were excluded (`counts`), the embedding job that produced the vectors is the
problem. If `degenerate` is set (fewer than k + 1 distinct kept rows) every kept row is noise at the origin and there
is no tree; the call still succeeds.

## What to persist

- **Per row:** label (cluster id, noise or excluded), strength, map coordinates. These are the engine's data, stored in
  whatever format it uses.
- **The model:** `tm.model.into_parts()` gives plain arrays (`ModelParts`) to store; `MapModel::from_parts` checks
  every length and range when you load it back. It holds the reduction (with the int8 scales fixed at fit time,
  when the reduction is int8), the cells, the fitted rows' coordinates, labels, strengths and the topic tree parents.
  `ModelParts::version` is the format (`MODEL_FORMAT_VERSION`, 2); models stored as version 1 still load.
- **Not the model's vectors:** `place` takes the fitted working vectors back from you (`fitted: &Vectors`). With no
  reduction and no sampling they are the input itself; otherwise they are the rows marked `Origin::Fitted`, in row
  order, truncated with the plan's reduction. Truncation is a prefix, so the stored full vectors are enough; for an
  int8 model rebuild them with `quantise(&fitted_rows, model.int8_scales().unwrap(), &control)`, which gives the
  fit's codes byte for byte.
- **The seed.** The same input, parameters and seed give the same bytes at any thread count, so a rebuild is
  reproducible.

## Placing daily items, and when to rebuild

A day's new items need not trigger a rebuild. `place(&model, &fitted, &new, &PlaceParams::default(), &control)` puts
each new row on the fitted map and gives it a label, a strength and a place on the 2-D map, using only that row and the
model: placing batch A then B gives the same bytes as placing them together. Placed rows never move fitted rows.

Each call returns a `Drift`; add the batches with `Drift::merge` and call `staleness(&model, &total, &thresholds)`.
It returns three measures and a recommendation:

| Measure | Rises when |
|---|---|
| `placed_share` | Placed rows are a large part of the map. |
| `noise_gap` | New material fits no cluster (noise share of placed rows minus the fit's). |
| `distance_ratio` | New rows land far from any fitted row. |

A rebuild is also recommended whenever the embedding model, the metric, the input dimension or the reduction changed
(`StalenessThresholds::current` against `MapModel::setup()`). Eval E5 (`docs/SCALE.md`, section 4) set one default:
`max_placed_share` 0.02. Past 2% placed rows, a map no longer agreed with a full rebuild within the seed floor on the
owner's questions. The noise gap and distance ratio have no default: in E5 neither moved while agreement fell. Raise
the share if you accept more drift between rebuilds; `rebuild_recommended` is set only by thresholds that are set (or
a hard reason).
After a rebuild, store the new model and start the drift total from zero.

Placing is also how the engine scales: when the plan says the rows do not fit, `topic_map` fits on a sample and places
the rest (`docs/SCALE.md`).

## The input report

`Vectors::report()` (and `TopicMap::report.input`) lists each excluded row with its reason (`NonFinite`, `ZeroNorm`,
`Constant`), the collapsed duplicates (`duplicate_of`: row, representative), counts per reason, and `degenerate`.
Exact duplicates are always collapsed; near duplicates only when you set `KnnParams::dup_eps` above 0. The default is 0:
in eval E4 every value above 0 cost small topics on real data (`docs/SCALE.md`, section 4). Posts that differ by a few characters have the same effect as exact duplicates once there are more than k of
them, so watch for rows whose neighbours are at distance 0 after rounding.

## Advice for noisy data

- **Cosine for text embeddings.** Pass `Metric::Cosine`; the engine normalises as it needs to.
- **Noise is normal.** On a corpus of short questions, 30 to 40% of rows are noise (30.1% at the default on 163k rows,
  35 to 40% at `min_cluster_size` 10); that is honest, not a failure. Do not tune it away.
- **`min_cluster_size` sets how many clusters.** Clusters are about 8 to 8.6 times `min_cluster_size` rows each on the
  measured corpus, so about n / (8 x min_cluster_size) clusters. Left unset it scales with the rows (ruling R12):
  `round(n / 3,000)` clamped to 10..=100, with `min_samples` 10, so 10 up to about 30,000 rows, 54 at 163,000 (about
  500 clusters there) and 100 from about 300,000. Set it to choose: 10 gives fine topics (BERTopic's default); 25
  gives fewer, more reproducible ones with the least noise; larger values give broad topics.
- **Excess of mass (default) over leaf.** Leaf gives 25 to 30% more clusters but leaves half the rows as noise.
- **No cluster takes more than a fifth of the rows** (`TopicMapParams::max_cluster_share`, 0.2 in every preset;
  ruling R21). Excess of mass can keep one huge cluster when its own stability beats the best split inside it: on
  200,000 arXiv abstracts some seeds and epoch counts gave 2 clusters for all rows. The cap replaces such a cluster by
  the best clusters inside it (about 240 to 300 topics there). It changed nothing on DBpedia 1M, on the 163k parenting
  questions or on arXiv samples of 20k and 5k (`docs/BENCHMARKS.md`, S21). A tighter cap is not the default: 5% also
  splits a coherent 7% "particle and nuclear physics" cluster that some arXiv seeds keep (more stable across seeds,
  3 points more noise), but on 5,000 rows it broke up a 12% cluster that every seed keeps. Lower it for finer maps of
  large corpora, raise it or set `None` when you expect one subject to dominate; `hdbscan.max_cluster_size` sets a
  fixed row count instead. The `hdbscan` library's other selection options (`cluster_selection_epsilon`,
  `cluster_selection_epsilon_max`, `allow_single_cluster`, `alpha`) are in `HdbscanParams`, off by default.
  Epsilon is a distance in the 5-D clustering space and merges fine clusters: 0.1 roughly halved DBpedia's clusters
  and noise, 0.2 left one cluster with most rows on every set measured, so it does not carry from corpus to corpus.
- **Reposts and templates.** Heavy repeats are collapsed; with 137 copies of one title the rows still count in cluster
  sizes. A group of identical rows with no other neighbours is not a cluster by itself by default
  (`CoreWeights::OwnOnce`; `All` makes it one).
- **Check stability.** Run two seeds and call `compare`: adjusted Rand index over clustered rows is typically 0.93 to 0.95
  and over all rows (noise as a class) 0.6 on real question data. Large drops mean the parameters are on a knife edge.
- **Keywords need your tokens.** `keywords` works on term ids from your own tokeniser; `TermIds::from_texts` is a
  simple fallback (lower-case, split on non-alphanumerics, your stop list).
- **Clustering the 2-D map directly is worse** than the default 5-D layout (about 2.5 times less reproducible across
  seeds); keep `ClusterSpace::Layout`. See `docs/ALGORITHMS.md`, part 7.
- **Transcripts and long documents.** Embed passages of 300 to 400 words in order and call `segment`; the defaults
  (`window` 1, `cutoff` -1, `min_len` 2) were fixed on 126 podcast episodes (`docs/ALGORITHMS.md`, part 11).
- **Private data.** Everything runs locally; the crate makes no network call and prints nothing.

## Examples

`examples/quickstart.rs` (vectors to labels), `topic_map.rs` (files in, TSV out; `plot.py` draws the map),
`segments.rs`, `stability.rs`, `place.rs` (fit half, place half, drift), `plan.rs` and `progress_cancel.rs`.
