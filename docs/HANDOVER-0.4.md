# rzn_cluster 0.4.0: handover to the product team

11 December 2026. Tag `v0.4.0` on `github.com/srv1n/rzn_cluster`, not yet published to crates.io.

## What it is

A Rust library that turns a set of embedding vectors into a topic map:

- every item gets a spot on a 2-D map;
- every item goes into a group, or is marked as fitting no group ("noise");
- the groups get a tree above them, so you can show 10 broad topics or 1,000 narrow ones;
- each group gets a few typical items and, if you pass the text, keywords.

New items can be placed on an existing map without rebuilding it. The library tells you when the map has
drifted far enough that a rebuild is due.

It is plain Rust with three dependencies (`matrixmultiply`, `rayon`, `tracing`). It needs no BLAS, no C
compiler and no system libraries. The same input, settings and seed give the same output byte for byte, on any
number of threads.

## How to call it

Use the `Standard` preset. The library's own default is `Draft`, which is meant for a quick first look at a
large dataset; its groups are rougher (numbers below).

```rust
use rzn_cluster::{Control, Metric, Quality, TopicMapParams, Vectors, topic_map};

// rows: one flat f32 slice, row-major, `dim` values per row
let v = Vectors::new(&rows, dim, Metric::Cosine)?;
let params = TopicMapParams { embedder: "embeddinggemma-2".into(), ..TopicMapParams::preset(Quality::Standard) };
let tm = topic_map(&v, &params, &Control { seed: 42, ..Default::default() })?;

// per row: tm.map.get(i) -> Option<[x, y]>, tm.clustering.labels.get(i) -> Cluster(id) | Noise | Excluded,
//          tm.clustering.strength[i]
// per group: tm.tree, tm.representatives
// to keep:   tm.model (see below), tm.report (what was excluded, and the plan with its reasons)
```

Long calls take a `Control` with a cancel flag and a progress callback, so a UI can show progress and stop a
build. Each step is also its own function (`knn_graph`, `layout`, `hdbscan`, `keywords`, `place`, ...) if you
need to swap one out.

## What to store

- **Per item:** group id (or noise), strength, map x/y.
- **The model:** `tm.model.into_parts()` returns plain arrays to store. `MapModel::from_parts` checks them when
  they are loaded back. It is versioned (format 2; format 1 still loads).
- **The seed.** With the seed, a rebuild gives the same map.
- The model does not hold the vectors. `place` asks for the fitted vectors back, so keep the stored embeddings.

Full guide: `docs/TOPIC_MAPS.md`.

## New items every day

1. `place(&model, &fitted, &new, ...)` puts new items on the map and gives each a group and a spot. Placing in
   batches gives the same result as placing all at once, and placing never moves existing items.
2. Add up each call's `Drift`, then call `staleness`.
3. The default says rebuild once placed items exceed 2% of the map. Past that point, on our own parenting data,
   the map stopped agreeing with a fresh build.
4. A rebuild is also flagged whenever the embedding model, metric, dimension or reduction changes.

## The three presets

Measured on an 8-core x86 server with 16 GB of RAM, for the whole pipeline.

"Recall" is the share of each item's true 15 nearest neighbours that the search found.

"Agreement" compares each preset's groups with the slowest, most careful preset (Thorough) using ARI, a
standard 0-to-1 score; 1 means identical groups. It is shown two ways: over all items, then over only the items
both runs put in a group. Two Thorough runs that differ only in the random seed are the baseline. Agreement at
that level means no loss you would notice.

| | Draft (library default) | **Standard (use this)** | Thorough |
|---|---|---|---|
| DBpedia 1M × 1,536 (OpenAI 3-large): time | 288 s | **394 s** | 496 s |
| Recall | 0.89 | **0.95** | 0.99 |
| Agreement with Thorough (baseline 0.71 / 0.97) | 0.62 / 0.92 | **0.69 / 0.94** | — |
| arXiv 200k × 768 (InstructorXL): time | 34–42 s | **47 s** | 62 s |
| Agreement with Thorough (baseline 0.70 / 0.95) | 0.55–0.65 / 0.67–0.94 | **0.71 / 0.95** | — |
| Extra memory at 1M | 0.8 GB | **1.2 GB** | 3.2 GB |

- **Memory.** The memory target is 700 bytes per item plus 0.5 GB. Draft and Standard stay inside it; Thorough
  may go over. If Thorough does not fit, the library drops to Standard and says so in `tm.report`.
- **Larger inputs.** arXiv's full 2.25M items took 17 minutes on the same server. The planner always uses every
  item when the data fits in memory. It falls back to int8, then to the first 512 numbers, and samples only as a
  last resort; `tm.report` gives the reason for each choice.
- **Against the Python tools.** On 1,536-number vectors our neighbour search beats pynndescent at the same recall.
  On 768-number vectors Draft and Standard are 20–30% slower, and Thorough is faster. On a 200k arXiv sample the
  whole pipeline took 34 s, against 52–160 s for umap-learn plus hdbscan.

Full tables: `docs/BENCHMARKS.md`.

## Settings worth knowing

| Setting | Default | When to change it |
|---|---|---|
| `TopicMapParams::preset(Quality::…)` | Draft | Use `Standard` in the product. |
| `max_cluster_share` | 0.5 | No group may hold more than half the items, which stops the map collapsing into one giant group. Lower it (for example 0.05) for finer maps of very large corpora. Set `None` if one subject really does dominate. |
| `hdbscan.min_cluster_size` | grows with n (54 at 163k, 100 at 1M and above) | Raise it for broader topics, lower it for finer ones. |
| `KnnParams` `codes`, `bits_min_dim`, `pool`, `bits_pool` | set by the preset | Tune the speed/recall trade for a specific embedding model. |
| `StalenessThresholds::max_placed_share` | 0.02 | Raise it if you accept more drift between rebuilds. |

## Known limits

- **EmbeddingGemma 2 has not been tested at scale.** The product is moving to EmbeddingGemma 2 (768 numbers),
  but the only EmbeddingGemma 2 data we have is the 163k parenting set. The tuning on it covered int8 against
  Matryoshka 512, the neighbour search settings, near-duplicates and when to rebuild.
  - The 1M-scale numbers come from OpenAI 3-large (1,536 numbers) and InstructorXL (768 numbers).
  - arXiv is the closest stand-in, since it also has 768 numbers.
  - At 768 numbers the 1-bit speed-up does not apply, so the presets search the full vectors.
  - Tracked as CLU-T-0021. The fix is to embed a public corpus with EmbeddingGemma 2, or wait until a product
    index passes 1M items.
- **Don't cut Matryoshka vectors to save time.** On DBpedia, cutting to 768 or 512 numbers lost more groups than
  the 1-bit codes did. The best trade was 1-bit codes on the full vector.
- **Groups can vary between seeds.** Two Thorough runs with different seeds score 0.70 agreement over all
  items. Most of the difference is items near the edge of a group moving into or out of noise: among items both
  runs put in a group, agreement is 0.95. Show groups as approximate, and rebuild with the same seed when you need
  the same map.
- **Noise is normal.** 30–60% of items fit no group on real data (27% on parenting questions, 44% on DBpedia, 54%
  on arXiv). These are items unlike anything else, not errors.
- **Build-time estimates run low.** On large runs the planner's time estimate is 23–38% under the real time, so
  don't show it to users as a promise.

## Where things are

| Document | What it covers |
|---|---|
| `README.md` | Plain-language introduction with diagrams |
| `docs/TOPIC_MAPS.md` | How to use it in an application |
| `docs/BENCHMARKS.md` | Public-data measurements (DBpedia, arXiv), presets, Matryoshka, the group-size guard |
| `docs/PERFORMANCE.md` | Synthetic scale runs up to 5M items, Mac and x86 |
| `docs/SCALE.md` | The planner's rules, and the evals on our own data |
| `docs/ALGORITHMS.md` | Each step's method and where it differs from the Python reference |
| `docs/SPEC-v1-fable.md` § 12 | Every decision taken (rulings R1 to R23) |
| `CHANGELOG.md` | What changed in 0.4.0 |
