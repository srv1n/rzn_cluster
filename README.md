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

Whole `topic_map` runs, 2-D map included.

| Machine | Data | Rows x numbers per row | Time | Groups |
|---|---|---|---|---|
| x86 server, 8 cores, 16 GB (Hetzner cx43) | DBpedia, OpenAI text-embedding-3-large | 1,000,000 x 1,536 | about 6 min | 997 |
| x86 server, same | arXiv abstracts, InstructorXL | 2,254,000 x 768 | about 17 min | 1,822 |
| MacBook Pro, M1 Pro, 32 GB | synthetic topics | 1,000,000 x 768 | 4.0 min | |
| MacBook Pro, same | synthetic topics | 5,000,000 x 256 | 30 min, 8.3 GB peak memory | 1,919 |

The Mac runs shared the machine with other work, so treat them as upper bounds.

### Against Python

200,000 arXiv papers (InstructorXL, 768 numbers), x86 server. Python is pynndescent, then umap-learn to 5-D, then
hdbscan or fast_hdbscan. "Match" compares the groups with the subject each paper's authors chose (ARI / NMI, higher
is better; rows in a group only).

| | kNN | 5-D layout | Grouping | Total | Groups | Noise | Match |
|---|---|---|---|---|---|---|---|
| rzn_cluster (2-D map included) | 10.4 s | 12.0 s | 2.2 s | **34.3 s** | 309 | 56% | 0.257 / 0.611 |
| umap-learn + fast_hdbscan | 4.6 s | 46.3 s | 1.0 s | 51.8 s | 255 | 53% | **0.388** / 0.620 |
| umap-learn + hdbscan | 4.6 s | 46.3 s | 8.4 s | 59.2 s | 285 | 56% | 0.261 / 0.611 |
| umap-learn seeded + fast_hdbscan | 6.0 s | 152.6 s | 1.0 s | 159.6 s | 262 | 52% | 0.385 / 0.615 |
| umap-learn seeded + hdbscan | 6.0 s | 152.6 s | 7.9 s | 166.5 s | 243 | 45% | 0.305 / 0.612 |

Python used 2.0 GB of memory, this library 0.76 GB. umap-learn only gives repeatable results when seeded, and then it
runs on one thread. Where we are behind: pynndescent finds neighbours 1.2 to 1.9 times faster at the same accuracy,
and fast_hdbscan's groups match the labels better by ARI.

On 1M x 768 on the M1 Pro, the whole Python pipeline (seeded) ran for more than 95 minutes before it was stopped;
this library took 4 minutes. HDBSCAN alone on a 1M DBpedia layout (server): about 3 times faster than hdbscan, and
1.7 times slower than fast_hdbscan.

Details, and the rest of the gaps, are in `docs/BENCHMARKS.md` and `docs/PERFORMANCE.md`.

## Smaller vectors: int8, 1-bit codes, Matryoshka cuts

Three ways to spend less memory or time per row. The planner uses them when the data doesn't fit, or you can call
[`quantise`] and [`reduce`] yourself.

```text
  1,536 numbers, 4 bytes each   ##################################################  6,144 bytes
  int8: 1 byte each             ############                                        1,536 bytes
  Matryoshka cut to 512         #################                                   2,048 bytes
  1-bit code (search only)      #                                                     196 bytes
```

Measured on DBpedia 1M (OpenAI text-embedding-3-large, 1,536 numbers). To judge the loss, each setup is compared
with a run on the full vectors, against how much two full runs with different seeds already differ (the "seed
floor").

| Setup | Neighbours found, of 100 | kNN time | Groups vs the full run | Verdict |
|---|---|---|---|---|
| Full vectors | 95 | 126 s | (reference; a reseed agrees 0.60) | |
| int8 copy | same as full | | agrees as much as a reseed | **no measurable loss** |
| 1-bit codes, checked on the full vectors (`Draft`) | 89 | 45 s | 0.66, above the seed floor | **best trade** |
| Matryoshka 768, 1-bit codes | 76 | 33 s | 0.56, below | loses topics |
| Matryoshka 512 | 77 | 64 s | 0.55, just below | at the edge |
| Matryoshka 512, 1-bit codes | 67 | 32 s | 0.51, below | loses topics |
| Matryoshka 256 | | | 0.44, well below | loses topics |

For topics: keep the full vector and let the 1-bit codes save the time; use int8 to save memory. Cut a Matryoshka
vector only when memory leaves no choice, and not below 512. The same pattern (int8 fine, 512 at the edge, 256 too far) held on EmbeddingGemma.

## What we learned along the way

- **Two runs never agree fully.** Changing only the seed moves the line between "group" and "noise" for many rows.
  On 1M DBpedia rows, two seeds agree 0.90 to 0.96 on rows both runs grouped, but only about 0.6 over all rows. Judge any
  change against that floor, not against 1.0.
- **Noise is a feature.** 25 to 55% of rows land in no group on real text. They are usually one-offs that nothing
  else is about.
- **HDBSCAN can collapse.** On some data it keeps almost everything as one giant group, because by its own score
  that group is worth more than all the splits inside it. Python's `hdbscan` does the same on the same layout. Two
  fixes in the defaults: the 5-D layout always gets 200 rounds (at 80 it collapsed in all four arXiv runs), and no
  group may hold more than half the grouped rows (`max_cluster_share`).
- **Cutting dimensions costs more than coarse numbers.** 1 bit per number over all 1,536 keeps more neighbours than
  full precision over the first 512.
- **The step that finds neighbours is the slow one to get right.** On synthetic data it found 99.9% of true
  neighbours; on real embeddings the first version found 93%. Real data is lumpier, and the fix (checking friends of
  friends, NN-Descent) is what the presets now tune.

## Under the hood

All the maths is plain Rust: matrix products go through the `matrixmultiply` crate, and the int8 distance has its own
AVX2 kernel on x86. It does not use Apple's Accelerate or any other BLAS. We tested whether Accelerate would be worth
it: it does matrix products about 2 to 3 times faster on an M1, but those are only about a quarter of a 1M run (the rest
is waiting on memory), so the whole run would drop from about 238 s to about 200 s. Not enough to give up "nothing to
install". k-means is the one step where it shows: about 3.5 times slower than scikit-learn on Accelerate at 100k rows,
and on par with it on x86.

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
[`quantise`]: https://docs.rs/rzn_cluster/latest/rzn_cluster/fn.quantise.html
[`reduce`]: https://docs.rs/rzn_cluster/latest/rzn_cluster/fn.reduce.html
[`staleness`]: https://docs.rs/rzn_cluster/latest/rzn_cluster/fn.staleness.html

## License

MIT
