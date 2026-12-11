# rzn_cluster

Give it a big pile of short texts that have been turned into numbers. It draws a map where similar texts sit close
together, finds the groups on that map, and names them. It is written in plain Rust and needs nothing installed on
the machine.

```toml
[dependencies]
rzn_cluster = "0.3"
```

This page starts from zero. If you already know what embeddings, UMAP and HDBSCAN are, skip to
[Quickstart](#quickstart).

## The idea, from the start

### A shoebox of letters

Say you have a shoebox with ten thousand letters and want to sort them into piles: letters about the garden, letters
about the grandchildren, letters from the bank. Nobody wrote the pile names down in advance. You read each letter, and
when two letters feel alike you put them near each other on the kitchen table. After a while, piles form by
themselves. Then you look at each pile and give it a name.

This library does that job for a computer, for a million letters, in a few minutes.

### Turning words into a place

A computer can't feel that two letters are alike. What it can do is turn each text into a list of numbers, called an
**embedding**. Other programs make these lists, for example OpenAI's embedding models or Google's EmbeddingGemma. They
are built so that texts about the same thing get similar lists.

Think of each list as an address. A list of two numbers is a spot on a sheet of paper: across, then up. A list of 768
numbers is a spot in a space with 768 directions. Nobody can picture that, but the rule is the same: **two texts that
mean similar things live near each other.**

```text
   "my tomatoes have blight"   ->  [0.12, -0.80, 0.33, ... 768 numbers]
   "best soil for tomatoes"    ->  [0.10, -0.78, 0.35, ...]   close to the first one
   "how to refinance a loan"   ->  [-0.65, 0.20, -0.41, ...]  far from both
```

This library starts at the numbers. You bring the embeddings; it never sees the text unless you ask for keywords.

### Step 1: find each text's neighbours

For every text, find the 15 or so texts closest to it. That gives a web where each text holds hands with its nearest
neighbours. This is the **nearest-neighbour graph** (kNN graph).

Checking every pair is too slow for a million texts: that is half a trillion distances. So the library first sorts the
texts into rough buckets and compares each text only with the nearest buckets. That gives each text a first guess at
its neighbours. Then it improves the guesses the way people find friends: your friends' friends are likely to be your
friends too. A few rounds of checking friends of friends (the method is called NN-Descent) improves the guesses.

To go faster on long embeddings, the search can compare short codes instead of the numbers themselves. Each text's
numbers are turned at random (the turn keeps distances), and each turned number is reduced to one bit: above zero or
not. 1,536 numbers become 192 bytes, and two texts are compared by counting the bits where they differ. The guesses
found this way are then checked again on the full numbers. Three presets choose how far the search goes:

| Preset | Neighbours found, of every 100 true ones (DBpedia, 1,536 numbers per text) | Compares |
|---|---|---|
| `Draft` (the default) | about 89 | 1-bit codes |
| `Standard` | about 95 | 1-bit codes |
| `Thorough` | about 99 | 1 byte per number |

Below 1,024 numbers per text the bits rank neighbours too coarsely, so `Draft` and `Standard` compare the numbers
themselves there (about 89 and 95 of 100 on arXiv, 768 numbers per text).

### Step 2: draw the map

Next, flatten the 768-direction space onto a sheet of paper, so a person can look at it. The method is in the spirit
of **UMAP**: put every text at a random spot, then keep nudging. Neighbours pull each other closer and strangers push
apart, a few hundred times over, until the picture settles. Texts that held hands in step 1 end up near each other on
the page.

The library makes two of these. One is flat (2 directions), for people to look at. The other has 5 directions and is
used only to find groups, because squashing everything into 2 loses detail. On large data the flat map gets 80 rounds
of nudging in `Draft` and 200 in the other presets. The 5-direction one always gets 200: with fewer, one test set
sometimes came out as just 2 groups.

### Step 3: find the piles

Now look at the 5-direction picture and find the crowded places. This is **HDBSCAN**. It works like looking at a city
from a plane at night: the bright patches are towns, and the dark spaces between them are countryside.

HDBSCAN has one habit that surprises people: it is allowed to say "this text doesn't belong to any pile". Those texts
are called **noise**. On real data, between a third and more than half of the texts can be noise, and that is fine: they are the odd
letters that are not about anything in particular, or about something nobody else wrote about.

### Step 4: piles inside piles

Piles have families. "Tomatoes" and "roses" both belong under "garden". The library joins the closest piles step by
step into a **topic tree**, so you can look at 10 big topics or 1,000 small ones from the same run.

### Step 5: names for the piles

For each pile it picks a few typical texts from near the middle (the **representatives**). If you give it the words of
each text, it also picks the words that show up a lot in this pile and seldom in the others (the **keywords**). Those
words are usually a good name for the pile.

### The whole trip

```text
   your texts
       |
       |  (some other program turns each text into numbers)
       v
   embeddings: one list of numbers per text
       |
       v
   1. neighbours      each text finds the ~15 texts closest to it
       |
       +------------------------------+
       v                              v
   2a. flat map (2-D)            2b. working map (5-D)
       for people to look at          for finding groups
       |                              |
       |                              v
       |                         3. piles (HDBSCAN): crowded places
       |                              |      some texts are "noise"
       |                              v
       |                         4. topic tree: piles inside piles
       |                              |
       |                              v
       |                         5. names: typical texts and keywords
       |                              |
       +------------------------------+
                      |
                      v
   the topic map: every text has a spot, a pile (or none) and a pile name
```

### New texts tomorrow

The map is built once. When new texts arrive the next day, you don't have to start over. The library keeps what it
learned (the **MapModel**), and `place` puts each new text on the existing map, next to its neighbours, in the pile
they belong to. After enough new texts have piled up somewhere the map didn't expect, `staleness` tells you it is time
to rebuild.

## When the pile is too big for the table

A million texts of 1,536 numbers each take 6 GB of memory before any work starts. Five million of 768 take 15 GB.
Before it does any work, the library runs a **planner**. The planner looks at the size of the data, how much memory
the machine has and how long you are willing to wait, then picks the cheapest way that still gives a good map:

```text
   how big is it?   n texts x d numbers, the machine's free memory, your time budget
         |
         v
   does the full data fit and finish in time? -- yes --> use it as it is
         | no
         v
   store each number in 1 byte instead of 4 (int8)?  -- fits --> use that
         | no                                         (results stay as close to the
         v                                             full run as two runs with
   keep only the first 512 numbers of each list         different seeds are)
   (works for embedding models trained for it,  -- fits --> use that
    called Matryoshka models)
         | no
         v
   build the map from a sample, then place the remaining texts on it
```

The plan comes back with the result, with a note for each choice, so you can see what was done and why.

## Things it promises

- **Same answer every time.** The same data, settings and seed give the same map, byte for byte, on 1 core or 64.
- **Nothing to install.** No BLAS, no C compiler, no system libraries, no `build.rs`. Three dependencies:
  `matrixmultiply`, `rayon` and `tracing`.
- **It says what it skipped.** Rows with missing values, all-zero rows and exact duplicates are reported, not silently
  dropped.
- **You can stop it.** Every long step takes a [`Control`] with a cancel flag and a progress callback.

## How fast

These were measured on an 8-core x86 server (Hetzner cx43, 16 GB of RAM). Full tables are in `docs/BENCHMARKS.md`
(public data) and `docs/PERFORMANCE.md` (synthetic data, MacBook and x86).

| Data | Texts | Numbers per text | Whole pipeline | Groups found |
|---|---|---|---|---|
| DBpedia articles, OpenAI text-embedding-3-large | 1,000,000 | 1,536 | about 6 minutes | 997 |
| arXiv abstracts, InstructorXL | 2,254,000 | 768 | about 17 minutes | 1,822 |

The library itself uses about 630 bytes of memory per text on top of the input.

Those runs used the settings from before the presets. The presets were timed later on another server of the same
type that ran about 1.5 times slower. On that server, the 1,000,000 DBpedia texts took:

| Preset | Whole pipeline | Groups found |
|---|---|---|
| Earlier settings | 10.0 minutes | 997 |
| `Draft` (the default) | 4.8 minutes | 1,049 |
| `Standard` | 6.6 minutes | 1,008 |
| `Thorough` | 8.3 minutes | 1,018 |

On the arXiv set, each paper also has subject labels chosen by its authors, so the piles can be checked against them.
On a 200,000-paper sample, the usual Python tools (umap-learn with hdbscan or fast_hdbscan) took 52 to 160 seconds.
This library took 34 seconds, and that includes drawing the 2-D map. By one common score (NMI), its piles match the
authors' labels about as well as the Python results do. By another (ARI), one of the Python combinations scores higher.
`docs/BENCHMARKS.md` has both scores.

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

`topic_map` runs every step in one call. The result holds:

- `map`: each row's spot on the 2-D map;
- `clustering`: each row's group, or noise, and how strongly it belongs;
- `tree`: the topic tree;
- `representatives`: typical rows per group;
- `model`: what `place` needs later;
- `report`: the input report and the plan.

`TopicMapParams::default()` is the `Draft` preset. `TopicMapParams::preset(Quality::Standard)` or
`Quality::Thorough` spend more time for neighbours closer to exact and longer layouts; any field can still be
changed afterwards. `skip_map: true` skips drawing the 2-D map when only the groups are needed.

Each step is also its own function, for when you want to swap one out or reuse a part:

| Function | What it does |
|---|---|
| [`knn_graph`] | Nearest neighbours of every row |
| [`layout`] | The map, in 2 or more directions |
| [`hdbscan`] | Groups and noise |
| [`kmeans`] | Plain k-means, when you want a fixed number of groups |
| [`centroids`], [`topic_tree`] | Group centres and the tree over them |
| [`representatives`], [`keywords`] | Typical rows and words per group |
| [`place`], [`staleness`] | New rows on a fitted map, and when to rebuild |
| [`segment`] | Splits one long transcript into topic stretches |
| [`compare`] | How much two runs agree |
| [`plan`] | The planner on its own, to see what it would do |

## Further reading

- `docs/TOPIC_MAPS.md`: using it in an application: what to save, placing daily items, when to rebuild, noisy data.
- `docs/ALGORITHMS.md`: each step's paper, and where this library differs from the reference implementation.
- `docs/SCALE.md`: data that doesn't fit in memory, and the planner's rules.
- `docs/BENCHMARKS.md` and `docs/PERFORMANCE.md`: the measurements.
- `examples/`: `quickstart`, `topic_map` (files in, TSV out), `segments`, `stability`, `place`, `plan` and
  `progress_cancel`. Run one with `cargo run --release --example quickstart`.

API reference: [docs.rs/rzn_cluster](https://docs.rs/rzn_cluster).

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
[`plan`]: https://docs.rs/rzn_cluster/latest/rzn_cluster/fn.plan.html
[`Control`]: https://docs.rs/rzn_cluster/latest/rzn_cluster/struct.Control.html

## License

MIT
