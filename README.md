# rzn_cluster

Topic maps from embedding vectors, in pure Rust: a kNN graph, a UMAP-style 2-D layout, HDBSCAN clusters, a topic
tree, representatives, keywords and topic segments. **No system libraries**: no BLAS, no `build.rs`, no features;
three dependencies (`matrixmultiply`, `rayon`, `tracing`). The same input, parameters and seed give the same output
at any thread count. API reference: [docs.rs/rzn_cluster](https://docs.rs/rzn_cluster).

```toml
[dependencies]
rzn_cluster = "0.3"
```

## Quickstart

```rust
use rzn_cluster::{Control, Label, Metric, TopicMapParams, Vectors, topic_map};

// 90 rows of 4 values: three groups far apart (rows are one flat slice, row-major).
let data: Vec<f32> = (0..90)
    .flat_map(|i| (0..4).map(move |j| if j == i % 3 { 10.0 } else { 0.0 } + (i / 3 + j) as f32 * 0.01))
    .collect();
let v = Vectors::new(&data, 4, Metric::Euclidean)?;

let params = TopicMapParams { ram_cap: Some(4 << 30), ..Default::default() };
let tm = topic_map(&v, &params, &Control { seed: 42, ..Default::default() })?;

assert_eq!(tm.clustering.labels.n_clusters(), 3);
assert!(matches!(tm.clustering.labels.get(0), Label::Cluster(_)));
let xy = tm.map.get(0); // Some([x, y]): the row's place on the 2-D map
assert!(xy.is_some());
# Ok::<(), rzn_cluster::Error>(())
```

## The pipeline

```text
Vectors (guards: NaN, zero rows, duplicates)
   |  plan(n, d, machine, budget)      what fits: reduction, kNN method, rows to fit, HDBSCAN path
   v
reduce (Matryoshka truncation) -> knn_graph -> layout (2-D map) + layout (5-D clustering space)
                                                 |                         |
                                                 |                      hdbscan -> labels, strength
                                                 v                         v
                                          map coordinates      centroids -> topic_tree, representatives
                                                 \                         /
                                                  MapModel -> place (new rows), staleness (rebuild?)
```

`topic_map` runs all of it in one call. Each step is also a function: [`knn_graph`], [`layout`], [`hdbscan`],
[`kmeans`], [`centroids`], [`topic_tree`], [`representatives`], [`keywords`], [`segment`] (topic segments of one
transcript), [`compare`] (stability of two runs), [`place`] and [`staleness`] (new rows on a fitted map). Long
functions take a [`Control`]: the seed, a cancel flag and a progress callback.

## Documents and examples

- `docs/TOPIC_MAPS.md`: how to use the engine (what to persist, placing daily items, when to rebuild, noisy data).
- `docs/ALGORITHMS.md`: each part's paper, how it differs from the reference implementation, its parameters.
- `docs/SCALE.md`: input that does not fit in memory, and the planner's rules. `docs/PERFORMANCE.md`: measured tables.
- `examples/`: `quickstart`, `topic_map` (files in, TSV out), `segments`, `stability`, `place`, `plan`,
  `progress_cancel`. Run one with `cargo run --release --example quickstart`.

[`knn_graph`]: https://docs.rs/rzn_cluster/latest/rzn_cluster/fn.knn_graph.html
[`layout`]: https://docs.rs/rzn_cluster/latest/rzn_cluster/fn.layout.html
[`hdbscan`]: https://docs.rs/rzn_cluster/latest/rzn_cluster/fn.hdbscan.html
[`kmeans`]: https://docs.rs/rzn_cluster/latest/rzn_cluster/fn.kmeans.html
[`centroids`]: https://docs.rs/rzn_cluster/latest/rzn_cluster/fn.centroids.html
[`topic_tree`]: https://docs.rs/rzn_cluster/latest/rzn_cluster/fn.topic_tree.html
[`representatives`]: https://docs.rs/rzn_cluster/latest/rzn_cluster/fn.representatives.html
[`keywords`]: https://docs.rs/rzn_cluster/latest/rzn_cluster/fn.keywords.html
[`segment`]: https://docs.rs/rzn_cluster/latest/rzn_cluster/fn.segment.html
[`compare`]: https://docs.rs/rzn_cluster/latest/rzn_cluster/fn.compare.html
[`place`]: https://docs.rs/rzn_cluster/latest/rzn_cluster/fn.place.html
[`staleness`]: https://docs.rs/rzn_cluster/latest/rzn_cluster/fn.staleness.html
[`Control`]: https://docs.rs/rzn_cluster/latest/rzn_cluster/struct.Control.html

## License

MIT
