# rzn_cluster

A clustering library in pure Rust. You give it vectors (usually text embeddings) and it groups them. It doesn't need
BLAS, a C compiler or any system libraries, and the same input and seed give the same result on any number of cores.

```toml
[dependencies]
rzn_cluster = "0.4"
```

## What it can do

| You want | Use | You get |
|---|---|---|
| Topics in a pile of texts, plus a map to look at | [`topic_map`] | Groups, noise, a 2-D map, a topic tree, typical rows and keywords per group |
| Groups found by density, with outliers left out | [`hdbscan`] | Groups and noise, matching Python's `hdbscan` 0.8 |
| A fixed number of groups | [`kmeans`] | k groups and their centres |
| Groups inside groups | [`topic_tree`] | A tree over the groups: 10 big topics or 1,000 small ones from one run |
| One long transcript split into topics | [`segment`] | Where each topic starts |
| New rows added to an existing map | [`place`], [`staleness`] | Each new row's spot and group, and when to rebuild |

## How a topic map is made

```text
  vectors (one row per text)
     |
     v
  1. neighbours     each row finds the ~15 rows closest to it
     |
     +---------------------------+
     v                           v
  2a. 2-D map                 2b. 5-D layout
      for people to look at       for finding groups
                                 |
                                 v
                              3. HDBSCAN: crowded places become groups,
                                 rows in empty places are noise
                                 |
                                 v
                              4. topic tree, typical rows, keywords
```

The layouts work like UMAP and the grouping is HDBSCAN. Noise is normal: on real text, a third or more of the rows can
belong to no group.

## Presets

| Preset | Neighbours found, of every 100 true ones | 1M DBpedia texts (a slower 8-core server than below) |
|---|---|---|
| `Draft` (default) | about 89 | 4.8 min |
| `Standard` | about 95 | 6.6 min |
| `Thorough` | about 99 | 8.3 min |

For large inputs, a planner picks how to fit the data in memory: full vectors, 1 byte per number, shorter vectors
(Matryoshka models only), or a sample with the rest placed afterwards. The result says what it chose and why.

```text
  fits as it is? --no--> 1 byte per number? --no--> first 512 numbers? --no--> sample, then place the rest
       |yes                  |fits                    |fits
       v                     v                        v
       run                   run                      run
```

## Examples

A topic map:

```rust
use rzn_cluster::{Control, Metric, Quality, TopicMapParams, Vectors, topic_map};

// 90 rows of 4 numbers in three clear groups (one flat, row-major slice).
let data: Vec<f32> = (0..90)
    .flat_map(|i| (0..4).map(move |j| if j == i % 3 { 10.0 } else { 0.0 } + (i / 3 + j) as f32 * 0.01))
    .collect();
let v = Vectors::new(&data, 4, Metric::Euclidean)?;

let params = TopicMapParams { ram_cap: Some(4 << 30), ..TopicMapParams::preset(Quality::Standard) };
let tm = topic_map(&v, &params, &Control { seed: 42, ..Default::default() })?;

assert_eq!(tm.clustering.labels.n_clusters(), 3);
let xy = tm.map.get(0); // the row's spot on the 2-D map
assert!(xy.is_some());
# Ok::<(), rzn_cluster::Error>(())
```

HDBSCAN on its own:

```rust
use rzn_cluster::{Control, HdbscanParams, Metric, Vectors, hdbscan};

let data: Vec<f32> = (0..90)
    .flat_map(|i| (0..4).map(move |j| if j == i % 3 { 10.0 } else { 0.0 } + (i / 3 + j) as f32 * 0.01))
    .collect();
let v = Vectors::new(&data, 4, Metric::Euclidean)?;

let p = HdbscanParams { min_cluster_size: Some(10), ..Default::default() };
let c = hdbscan(&v, &p, &Control::default())?;
assert_eq!(c.labels.n_clusters(), 3);
# Ok::<(), rzn_cluster::Error>(())
```

k-means:

```rust
use rzn_cluster::{Control, KMeansParams, Metric, Vectors, kmeans};

let data: Vec<f32> = (0..90)
    .flat_map(|i| (0..4).map(move |j| if j == i % 3 { 10.0 } else { 0.0 } + (i / 3 + j) as f32 * 0.01))
    .collect();
let v = Vectors::new(&data, 4, Metric::Euclidean)?;

let fit = kmeans(&v, &KMeansParams { k: 3, ..Default::default() }, &Control::default())?;
assert_eq!(fit.centroids.len(), 3 * 4);
# Ok::<(), rzn_cluster::Error>(())
```

Splitting a transcript:

```rust
use rzn_cluster::{Metric, SegmentParams, Vectors, segment};

// 12 passages: the first 6 about one thing, the last 6 about another.
let mut data = Vec::new();
for i in 0..12 {
    data.extend_from_slice(if i < 6 { &[1.0, 0.1, 0.0] } else { &[0.0, 0.1, 1.0] });
}
let v = Vectors::new(&data, 3, Metric::Cosine)?;
let starts = segment(&v, &SegmentParams { window: 2, cutoff: 0.5, min_len: 2, max_len: None })?;
assert_eq!(starts, vec![0, 6]);
# Ok::<(), rzn_cluster::Error>(())
```

More in `examples/`: `quickstart`, `topic_map` (files in, TSV out), `place`, `segments`, `stability`, `plan` and
`progress_cancel`. Run one with `cargo run --release --example quickstart`.

## Measured

On an 8-core x86 server with 16 GB of RAM (Hetzner cx43):

| Data | Rows | Numbers per row | Time | Groups |
|---|---|---|---|---|
| DBpedia, OpenAI text-embedding-3-large | 1,000,000 | 1,536 | about 6 min | 997 |
| arXiv abstracts, InstructorXL | 2,254,000 | 768 | about 17 min | 1,822 |

On 200,000 arXiv papers it took 34 s, where umap-learn with hdbscan or fast_hdbscan took 52 to 160 s. Agreement with
the authors' subject labels is about the same by one score (NMI) and lower than one Python setup by another (ARI).
Details, and where it falls short, are in `docs/BENCHMARKS.md` and `docs/PERFORMANCE.md`.

## More

- `docs/TOPIC_MAPS.md`: using it in an application: what to save, adding rows daily, when to rebuild.
- `docs/ALGORITHMS.md`: the papers behind each step, and where this library differs from them.
- `docs/SCALE.md`: data larger than memory, and the planner's rules.
- API reference: [docs.rs/rzn_cluster](https://docs.rs/rzn_cluster).

[`topic_map`]: https://docs.rs/rzn_cluster/latest/rzn_cluster/fn.topic_map.html
[`hdbscan`]: https://docs.rs/rzn_cluster/latest/rzn_cluster/fn.hdbscan.html
[`kmeans`]: https://docs.rs/rzn_cluster/latest/rzn_cluster/fn.kmeans.html
[`topic_tree`]: https://docs.rs/rzn_cluster/latest/rzn_cluster/fn.topic_tree.html
[`segment`]: https://docs.rs/rzn_cluster/latest/rzn_cluster/fn.segment.html
[`place`]: https://docs.rs/rzn_cluster/latest/rzn_cluster/fn.place.html
[`staleness`]: https://docs.rs/rzn_cluster/latest/rzn_cluster/fn.staleness.html

## License

MIT
