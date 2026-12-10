# rzn_cluster v1: rewrite spec

Status: draft for review, 10 Dec 2026. Written by Claude from the v0.2 code and the RZN topic-maps
playbook (`rzn/backend/docs/system/knowledge-packs/topic-maps-playbook.md`). A Fable review comes before any
build. An independent spec from Fable, written from `docs/FABLE-BRIEF.md` alone, is compared with this one,
and the two are merged.

## 1. Why rewrite

v0.2 was hand-written before agents. It works, but it is a thin wrapper around other crates and is shaped wrong for
the job it now has.

| Problem in v0.2 | Effect |
|---|---|
| Input is `Vec<Vec<f64>>` or an ndarray `f64` view | Embeddings are `f32`. The engine holds them as one row-major Arrow buffer. Every call copies, and doubles the memory |
| The array path copies every row (`outer_iter().map(to_vec)`) before reduction | 1M × 768 vectors become 6 GB of copies |
| Wraps `linfa`, `petal-clustering`, `annembed` and `hnsw_rs` | Four different data models, `ndarray 0.15` (the workspace has 0.16), `annembed` pinned at `=0.1.3`. `ndarray-linalg` and BLAS bring the `build.rs` Accelerate link and the `.cargo` rustflags |
| GMM | Unused for topic maps, and it is the reason for the linear-algebra dependency |
| Outliers: "0" in one algorithm, `None` in another | Callers must special-case each algorithm |
| No progress reporting, no cancellation, no `tracing` | The engine cannot report progress or kill a long build step |
| Many positional arguments plus parameter structs, two ways to call each algorithm | Two APIs to maintain |
| No reference-quality tests against known implementations | Nobody can say whether the UMAP-like layout is any good |

No one depends on v0.2, so v1 breaks the API freely and keeps no compatibility layer.

## 2. Who uses it

1. **The RZN index engine**, at index build time, in the cloud and on the desktop (the same engine). It
   builds topic maps over passages, chapters, documents or cards: a 2-D map, a two- or three-level topic tree, noise,
   topic segments in transcripts and keywords for each cluster. The results are stored with the index. Search never
   calls this crate.
2. **The public**: an MIT crate on crates.io. It must stand alone and say nothing about RZN.

## 3. Scale and speed targets

- n: from 1k up to **5M** vectors. d: 64 to 1,024 (EmbeddingGemma gives 768, or 256 with truncation).
- Hardware the targets are measured on: an M-series MacBook with 10 cores, and a Hetzner cx43 (8 vCPU, 16 GB).
- First targets, at 1M × 768 `f32` on the MacBook. The first benchmark story confirms or resets them, and Sarav approves the final numbers:

| Step | Target |
|---|---|
| kNN graph, k = 15, NN-descent, recall@15 ≥ 0.95 | ≤ 8 min |
| K-Means, k = 1,000, mini-batch | ≤ 2 min |
| UMAP to 2-D from the graph | ≤ 8 min |
| HDBSCAN on a 10-D UMAP layout | ≤ 3 min |
| Agglomerative (Ward) on 5,000 centroids | ≤ 5 s |
| Peak memory over the input | ≤ 1.5 × the input size (the input is borrowed, never copied) |

## 4. What v1 contains

Every algorithm is written in this crate. External crates are used as test oracles only, never at runtime.

| # | Part | What it does | Replaces |
|---|---|---|---|
| A | **Data view** | `Vectors<'a>`: a borrowed `&'a [f32]`, row-major, with `dim`. Validates once: length divisible by `dim`, all values finite. Optional `normalize()` into an owned copy, only when asked | ndarray inputs, `validation.rs`, `utils.rs` conversions |
| B | **Distances** | Cosine, dot and Euclidean over `f32`. Inner loops are written in fixed-width chunks so the compiler vectorises them (no `unsafe`, no SIMD crate). Batched kernels for one-to-many and many-to-many | `metrics.rs`, `utils.rs` distances |
| C | **kNN graph** | Exact blocked search for n ≤ 50k (configurable), NN-descent (Dong et al. 2011) above that. Output: a compact `KnnGraph` (`u32` ids, `f32` distances, k per row). Shared by UMAP and HDBSCAN, so it is built once | `hnsw_rs` |
| D | **K-Means** | k-means++ seeding (k-means‖ when n is large), Lloyd iterations in parallel, a mini-batch mode (Sculley 2010) and a spherical (cosine) mode. Empty clusters are re-seeded. Outputs labels, centroids, inertia, iterations | `linfa-clustering` K-Means |
| E | **Agglomerative** | Ward, average and complete linkage over up to about 20k points (the centroids). Output: a linkage matrix in the SciPy layout, `cut_k(k)`, `cut_distance(t)` | new |
| F | **UMAP** | Fuzzy simplicial set from the kNN graph (binary search per point for ρ and σ), symmetrised; the a and b parameters fitted from `min_dist` and `spread`; PCA initialisation (randomised SVD written here); SGD with negative sampling. `n_components` from 2 to 50. `transform(new_points)` places new points from their neighbours, so an updated index can add items without a full re-layout | `annembed` |
| G | **HDBSCAN** | Core distances from the kNN graph, a minimum spanning tree (Borůvka over the mutual-reachability graph, exact Prim for small n), the condensed tree, cluster selection by excess of mass or leaf, GLOSH outlier scores | `petal-clustering` |
| H | **Segmentation** | Splits a sequence of vectors (the passages of a transcript or a long document, in order) into topic segments. Uses the depth of dips in the similarity between neighbours (TextTiling, Hearst 1997), with a smoothing window, a minimum segment length and an optional segment count. If the source gives its own boundaries (chapters), they pass through unchanged | new |
| I | **Cluster terms** | c-TF-IDF (Grootendorst 2022): given each item's term ids or strings and its cluster, returns the top terms per cluster. The caller tokenises | new |
| J | **Quality metrics** | Silhouette on a sample, adjusted Rand index and NMI (to compare two runs for stability), cluster size stats, and **representatives**: the m items nearest each centroid plus r random ones, which feed cluster naming and intruder checks | `metrics.rs` |

**Dropped:** GMM, the ndarray API, the BLAS features, `build.rs`, the `.cargo` rustflags, `group_by_cluster`
(a one-liner for the caller).

## 5. API shape

Builders throughout, one way to call each algorithm, results as plain owned structs.

```rust
use rzn_cluster::{Vectors, Metric, KnnGraph, Umap, KMeans, Agglomerative, Linkage, Hdbscan, Label};

let v = Vectors::new(&values, 768)?;                      // borrowed, validated once
let graph = KnnGraph::builder().k(15).metric(Metric::Cosine).seed(7).build(&v)?;
let map = Umap::builder().n_components(2).min_dist(0.1).seed(7).build().fit(&graph)?;
let leaves = KMeans::builder().k(400).seed(7).build().fit(map.as_vectors())?;
let tree = Agglomerative::new(Linkage::Ward).fit(leaves.centroids())?;
let top = tree.cut_k(12)?;                                // leaf cluster -> category
let dense = Hdbscan::builder().min_cluster_size(25).build().fit(&graph)?;
match dense.labels()[i] { Label::Cluster(c) => {}, Label::Noise => {} }
```

The rules behind it:
- **Labels:** every clustering returns `Vec<Label>`, where `Label` is `Cluster(u32)` or `Noise`. Algorithms that have no notion of noise never return `Noise`.
- **Errors:** one public `Error` enum (`thiserror` 2, `#[non_exhaustive]`). No `unwrap`, `expect` or `panic!` outside tests.
  Bad input gives an error, never a panic.
- **Progress and cancellation:** every long `fit` and `build` has a `_with(&Ctx)` form. `Ctx` carries an optional
  progress callback (`stage`, `done`, `total`) and a `CancelToken`, checked between iterations or blocks. Cancelling
  returns `Error::Cancelled` quickly and leaves nothing half-written.
- **Logging:** `tracing` spans per stage, with item counts and elapsed time. Nothing is written to stdout.
- **Threads:** Rayon. The caller can pass a `ThreadPool`; otherwise the global pool is used.
- **Determinism:** every random step takes a seed. The same input, seed and thread count give the same output.
  `deterministic(true)` makes the parallel SGD of UMAP sequential, so the result does not depend on the thread count.
- **Memory:** input is borrowed. No n × n matrix is ever built (except in exact kNN blocks, bounded by
  configuration). Results are compact (`u32`, `f32`).
- **Feature `serde`** (off by default): `Serialize` and `Deserialize` on result types.

## 6. Dependencies

| Crate | Why | Version |
|---|---|---|
| `rayon` | parallel loops | 1.11 (as in the RZN workspace) |
| `thiserror` | the error enum | 2 |
| `tracing` | spans | 0.1 |
| `serde` | optional feature | 1 |

Random numbers come from a small xoshiro256++ written in the crate (about 40 lines). Its output never changes
between versions, so a seed means the same thing forever, which `rand`'s `SmallRng` does not promise. Nothing else at
runtime.

Development dependencies: `criterion` (benchmarks), `approx`, and `petal-clustering` and `linfa-clustering` as
oracles in comparison tests only, at their current versions. Edition 2024. MSRV: Rust 1.85 or the earliest version that
builds; CI checks it.

## 7. Proof

1. **Reference fixtures.** A Python script (`tools/make_fixtures.py`, run by hand and kept in the repo) writes small
   fixtures and the results of scikit-learn, umap-learn, hdbscan and pynndescent. They are committed as compact
   binary files under 5 MB in total. Datasets:
   - Gaussian blobs;
   - moons;
   - 10k real sentence embeddings, from a public dataset with a permissive licence.
2. **Pass bars:**

   | Part | Bar |
   |---|---|
   | NN-descent | recall@15 ≥ 0.95 against exact search |
   | K-Means | inertia within 1% of scikit-learn from the same seeding |
   | HDBSCAN | adjusted Rand index ≥ 0.95 against `hdbscan` (Python), and the same noise count within 2% |
   | UMAP | trustworthiness@15 within 0.02 of umap-learn, and the k-NN preservation within 0.03 |
   | Agglomerative | the same merges as SciPy `linkage` on the fixtures |
   | Segmentation | on synthetic sequences with planted boundaries, F1 ≥ 0.9 within ±1 position |
3. **Property tests:**
   - same seed gives same output;
   - no NaN in any result;
   - labels are within range;
   - cancelling returns quickly;
   - bad input returns an error.
4. **Benchmarks:** Criterion micro-benchmarks, plus `examples/bench_real.rs` on 100k and 1M real embeddings,
   with peak memory. Results are recorded in `PERFORMANCE.md` with machine, commit and date.
5. **CI:** build, test, `clippy -D warnings`, docs (`missing_docs` denied), MSRV, `cargo deny` (licences and advisories).

## 8. Docs and examples

- **README:** what it is; a 20-line quickstart; the topic-map pipeline end to end (kNN graph, UMAP, two-level
  clustering, representatives, c-TF-IDF); speed numbers; and when to use HDBSCAN rather than K-Means.
- **docs.rs:** every public item documented, with a runnable example per algorithm.
- **`ALGORITHMS.md`:** each algorithm with its paper and the places this crate departs from it:
  - McInnes et al. 2018 (UMAP);
  - Dong et al. 2011 (NN-descent);
  - Campello et al. 2013 and McInnes et al. 2017 (HDBSCAN);
  - Arthur and Vassilvitskii 2007 (k-means++);
  - Bahmani et al. 2012 (k-means‖);
  - Sculley 2010 (mini-batch K-Means);
  - Hearst 1997 (TextTiling);
  - Grootendorst 2022 (c-TF-IDF).
- **Examples:**
  - `quickstart`;
  - `topic_map` (a small bundled embedding set, writing a CSV of x, y, leaf and category);
  - `segment_transcript`;
  - `bench_real`.
- **Removed:** the internal notes (`OPEN_SOURCE_REVIEW.md`, `VALIDATION_SUMMARY.md`,
  `PERFORMANCE_OPTIMIZATIONS.md`). Their useful points are folded into the docs above.

## 9. Out of scope

Embedding, tokenising, model calls to name clusters, plotting, storage. The RZN engine does these; a public user
brings their own.

## 10. Stories (build order)

S1 comes first. After it, S2, S3, S4, S8 and S9 own separate files and can run in parallel. S5 and S6 need S2.

| Story | Scope | Done when |
|---|---|---|
| S1 Foundations | the crate layout, `Vectors`, `Error`, `Ctx` (progress, cancel), xoshiro, the distance kernels, CI, deleting v0.2 | tests for validation, kernels against naive loops, and determinism pass; CI is green |
| S2 kNN graph | exact blocked search and NN-descent | the recall bar met on fixtures; the 1M benchmark recorded |
| S3 K-Means | ++ and ‖ seeding, Lloyd, mini-batch, spherical | the inertia bar met; the 1M benchmark recorded |
| S4 Agglomerative | Ward, average, complete; the cuts | SciPy parity on fixtures |
| S5 UMAP | fit and transform, PCA initialisation | the trustworthiness bar met; the 1M benchmark recorded |
| S6 HDBSCAN | MST, condensed tree, EOM and leaf selection, GLOSH | the adjusted Rand bar met; the benchmark recorded |
| S7 Fixtures | `make_fixtures.py` and the committed fixtures | run once; S2 to S6 use them (S7 runs alongside S1) |
| S8 Segmentation and terms | TextTiling-style segmentation, c-TF-IDF | the planted-boundary bar met; term tests pass |
| S9 Metrics | silhouette, adjusted Rand index, NMI, representatives | checked against scikit-learn values |
| S10 Docs and release | README, ALGORITHMS.md, examples, PERFORMANCE.md | the docs build with no missing docs; Sarav approves publishing |

Who builds: Opus for S2, S5 and S6 (the algorithms that are hard to get right), Sonnet for the rest. Each story lands as
its own commit. The central gate runs once per wave, not per agent.

## 11. Open for Sarav

1. Should HDBSCAN be in v1, or follow it? The playbook uses K-Means on the layout, as Alammar does. HDBSCAN is the
   most work and is mainly for noise. Recommendation: keep it in v1, but last in the order.
2. Publish to crates.io when it is done, or keep it as a git dependency until the engine has used it?
