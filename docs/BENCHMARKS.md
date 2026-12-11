# Public benchmarks (story S18)

Real embeddings, public data, one rented 8-core x86 box (10 and 11 Dec 2026). Two sets: 1M DBpedia entities
embedded by OpenAI `text-embedding-3-large` (1,536 values), and 2.25M arXiv abstracts embedded by
InstructorXL (768), with each paper's arXiv category as a human label.

## Summary

- **The whole topic map of 1M DBpedia rows at 1,536 dimensions takes about 6 minutes** (350 and 376 s in
  two runs) and 6.8 GB of heap (7.1 GB peak RSS), of which 6.1 GB is the input itself: the crate's own working memory is 632 bytes per row, under the
  spec's 700. It finds about 1,000 topics (44% of rows left as noise) that read well: English parishes,
  Japanese towns, jazz musicians, radio stations, flowering plants (examples below).
- **The planner chose full precision** (it fits), partitioned kNN with 8 probes and graph HDBSCAN, and
  estimated 352 s for the 376 s it took. For 2.25M arXiv rows it estimated 661 s for 993 s.
- **int8 keeps the map; Matryoshka 512 nearly does; 256 does not.** Against the full run, int8 keeps 97.8%
  of every row's neighbours and clusters at ARI 0.95 on the clustered rows, inside the seed floor (two seeds
  at full precision: 94.8% and 0.96). 512 keeps 77% of neighbours (0.94 ARI), just outside; 256 keeps 62%
  (0.79), well outside. This agrees with ruling R9. But int8 was 25% slower than full precision here (437 s
  against 350 s at the same code; its refinement pass is 2.5 times slower), and it only saves memory when the caller drops the `f32` input.
- **The kNN step is the weak part on real data.** Recall against exact is 0.927 with the defaults (the
  bar is 0.90), against 0.9994 on S14's synthetic data. pynndescent reaches the same recall 1.65 to 2.8 times
  faster on these 1,536-d vectors, so spec 5.4's "no slower at equal recall" fails here. **S19** (section below)
  replaced the refinement with NN-Descent: the default now reaches 0.984 on DBpedia (0.99 needs a pool over
  the memory target) and 0.996 on arXiv 200k, still about 1.9 times pynndescent's time on DBpedia and 1.2 to
  1.4 times on arXiv at matching recall. HDBSCAN is 0.30
  times hdbscan and 1.66 times fast_hdbscan on the same layout.
- **Against the arXiv categories the clusters score like the Python pipeline's**: on a 200k sample, ARI
  0.26 and NMI 0.61 against the fine category for the crate, 0.26 to 0.39 and 0.61 to 0.62 for
  umap-learn with hdbscan or fast_hdbscan, while the crate's whole run takes 34 s against 52 s (unseeded
  umap-learn) or 160 s (seeded). On all 2.25M rows: ARI 0.32 at the 10-node tree level against the 37
  archives, NMI 0.57 for the clusters against the 171 categories. 61% of the papers are noise at R12's
  settings, and with noise counted as one class every score is near 0.

## Machine

| | |
|---|---|
| Box | Hetzner cx43, rented for these runs (10 and 11 Dec 2026, UTC evening of 10 Dec) |
| CPU | AMD EPYC-Rome, 8 vCPU (1 thread per core), 16 MiB L3; no AVX-512 |
| RAM | 16 GB (15.99 GB `MemTotal`; `Machine::detect` reads 16.4e9 bytes), 8 GB swap, unused |
| OS | Ubuntu 24.04.5 LTS, Linux 6.8.0 |
| Rust | rustc 1.100.0, release profile (`codegen-units = 1`), 8 Rayon threads |
| Python | 3.12.3: NumPy 2.5.5 (OpenBLAS 0.3.34), SciPy 1.18.1, scikit-learn 1.10.0, umap-learn 0.6.0, pynndescent 0.8.0, hdbscan 0.8.44, fast_hdbscan 0.3.4, Numba 0.68.1, pyarrow 26.0.1 |
| Kernel rate | `calibrate()`: 602 GFLOP/s before the first DBpedia run |

Every job ran alone, as a `systemd-run` unit, one at a time. The 1-minute load average is given beside the
timings; it includes the job itself (about 7 to 8 while a Rust step runs on 8 threads).

## Data

| Set | Rows x dim | Model | Source | Licence (dataset card) |
|---|---|---|---|---|
| DBpedia entities | 1,000,000 x 1,536 | OpenAI `text-embedding-3-large` at 1,536 (Matryoshka-trained: a prefix of the vector is itself an embedding) of title + text | [Qdrant/dbpedia-entities-openai3-text-embedding-3-large-1536-1M](https://huggingface.co/datasets/Qdrant/dbpedia-entities-openai3-text-embedding-3-large-1536-1M), the first 1M entries of [BeIR/dbpedia-entity](https://huggingface.co/datasets/BeIR/dbpedia-entity) | MIT (card). The text is DBpedia abstracts of Wikipedia articles (CC BY-SA); titles are quoted below. |
| arXiv abstracts | 2,254,000 x 768 | InstructorXL, instruction "Represent the Research Paper abstract for retrieval; Input:" | [Qdrant/arxiv-abstracts-instructorxl-embeddings](https://huggingface.co/datasets/Qdrant/arxiv-abstracts-instructorxl-embeddings) (vectors from the Alexandria Index) | None declared on the card. |
| arXiv categories | 2,689,088 papers | (its own embeddings are not used) | [nomadicsynth/arxiv-dataset-abstract-embeddings](https://huggingface.co/datasets/nomadicsynth/arxiv-dataset-abstract-embeddings): arXiv metadata with an `id` and a `categories` column; only those two are read | None declared on the card. The arXiv metadata snapshot it carries is published by Cornell on Kaggle under CC0. |

**Joining the categories.** The InstructorXL set keeps each paper's arXiv identifier in its `DOI` column, in
the same form as the metadata's `id` (`2003.05463`, `cond-mat/0406106`); both are trimmed and any version
suffix (`v2`) is dropped. **All 2,254,000 rows joined (join rate 100%)**, with no duplicate ids. The label of
a paper is its first (primary) category, for example `cs.LG`, and its archive is the part before the dot
(`cs`, `math`, `hep-ph`, `cond-mat`). The rows cover 171 first categories in 37 archives (including retired
archives such as `alg-geom` and `chao-dyn`, which are kept as they are). The largest archives: math 455,327,
cs 416,101, cond-mat 294,259, astro-ph 283,155, physics 161,414, hep-ph 126,144, hep-th 100,596, quant-ph
98,207.

## How to reproduce

Everything is in `benches/public/`; nothing reads a private file or calls a network service other than the
Hugging Face download.

| File | Does |
|---|---|
| `run_all.sh` | The driver. `benches/public/run_all.sh` with no argument runs every stage from a clean Linux box: `setup` (uv, Python 3.12 venv with the versions above, Rust 1.100), `fetch` (the three Hugging Face snapshots, about 21 GB), `prepare`, `build`, `dbpedia`, `dbpedia-compare`, `dbpedia-python`, `arxiv`, `arxiv-python`. Name stages to run some of them. `WORK` (default `/work`) holds data, venv, runs and logs. |
| `prepare.py` | Parquet to raw row-major `f32` (header line `f32 <rows> <cols>`), plus DBpedia titles and term ids for the keywords, and the arXiv category join. |
| `main.rs` (bench `public`) | `map`: `topic_map` with a per-stage timeline and a counting allocator, writing labels, tree levels per row, representatives, c-TF-IDF keywords and `summary.json`. `graph`: the kNN graph `topic_map` builds (same plan, same seed, so the same graph), the 5-D layout and this crate's HDBSCAN on it. `compare`: the crate's `compare` of two label files. `keywords`, `plan`. |
| `score.py` | Exact neighbours of 2,000 rows (NumPy), recall, kNN overlap, ARI/NMI against the arXiv labels, the example topics, and the Python baselines (pynndescent, umap-learn, hdbscan, fast_hdbscan). |

Disk: about 21 GB of downloads and 13 GB of raw files. Peak heap: 8.9 GB (the 512 run, which keeps the
1,536-d input in RAM beside its 512-d working copy).

## DBpedia 1M x 1,536: the full pipeline

`public map dbpedia.f32 <run> [--reduce m] [--seed s]`: `topic_map` with the crate's defaults (kNN k 15,
2-D map, 5-D clustering space with `min_dist` 0, tree levels 50 and 10) and the planner's plan for this
machine. **HDBSCAN uses ruling R12's values, `min_cluster_size` 100 (n / 3,000 clamped to 10..100) and
`min_samples` 10**: the runs before the P1 merge passed them explicitly, and since P1 they are the crate's
`HdbscanParams::default()`, so every run here has the same settings (the old default of 10 is a separate
run below). The reduced runs pass a plan whose only change is `Reduction::Truncate(m)` or
`Reduction::Int8`, so `topic_map` makes its own working copy (renormalised after a truncation). The input
stays in RAM in every run; with a reduction a caller could drop it after the copy.

**The plan the planner picked** (full dimension; `calibrate()` 602 GFLOP/s):

```
rule 1: 1000000 fitted rows, above 30000: partitioned kNN with 8 probes
rule 2: peak 985.9 MB within 14.4 GB available (16.4 GB RAM less 2.0 GB reserve); 600 bytes per fitted row (measured in S14)
rule 3: full dimension 1536: no reduction (it fits)
rule 7: 1000000 fitted rows, above 5000: graph HDBSCAN
rule 8: estimated 352.0 s at 602 GFLOP/s (time constants measured in S14 on an M1 Pro)
```

Measured 376.2 s and 349.7 s, so the estimate was within 7%. The rule 2 peak excludes the input (the input is the caller's);
measured working memory was 0.632 GB against the 0.986 GB estimate.

### Time per stage and memory

Seconds per stage (span from the stage's first progress report to the next stage's). The kNN step is
Partition + Neighbors + Refine; HDBSCAN includes its own kNN on the 5-D layout. Heap from the counting
allocator; "working" is the peak less the 6.144 GB input. The 1-minute load is at the start and end of each
run (the run itself accounts for about 7).

| Run | Reduce | kNN | 2-D map | 5-D space | HDBSCAN | Describe | **topic_map** | Peak heap GB | Working GB (bytes per row) | Clusters | Noise | Load |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Full 1,536, seed 1 | | 151.6 (11.0 / 100.0 / 40.6) | 64.2 | 139.6 | 20.2 | 0.6 | **376.2** | 6.776 | 0.632 (632) | 1,018 | 44.2% | 3.6 to 7.4 |
| Full 1,536, seed 2 | | 146.2 (10.6 / 95.0 / 40.6) | 59.7 | 152.5 | 19.0 | 0.5 | **377.9** | 6.776 | 0.632 (632) | 977 | 43.0% | 5.9 to 8.0 |
| Full 1,536, seed 1, rerun at code `2a258ba` | | 143.7 (10.8 / 94.4 / 38.6) | 57.4 | 129.0 | 19.1 | 0.5 | **349.7** | 6.776 (RSS 7.14) | 0.632 (632) | 1,018 | 44.2% | 1.1 to 7.1 |
| int8 working copy (code `2a258ba`) | 2.8 | 205.9 (11.7 / 97.9 / 96.2) | 62.0 | 145.8 | 19.3 | 1.0 | **436.7** | 8.328 (RSS 8.66) | 2.184 (2,184: 1,536 of them the int8 copy) | 1,009 | 43.6% | 5.8 to 7.0 |
| Truncated to 512 | 1.1 | 63.2 (3.9 / 38.5 / 20.8) | 59.6 | 142.0 | 19.3 | 0.4 | **285.4** | 8.836 | 2.692 (2,692: 2,048 of them the 512-d copy) | 1,053 | 43.9% | 6.3 to 7.6 |
| Truncated to 256 | 0.6 | 43.9 (2.1 / 24.8 / 17.0) | 57.9 | 136.3 | 19.8 | 0.2 | **258.6** | 7.811 | 1.667 (1,667: 1,024 of them the copy) | 964 | 41.2% | 6.6 to 7.0 |

Guards (`Vectors::new`) took 0.8 s before each run: no row excluded, no exact duplicate. Reading the 6.1 GB
file took 3.0 s. Keywords (crate c-TF-IDF over 28.3M term ids, 55,372 terms) took 0.22 s.

- **Working memory is 632 bytes per row at full dimension**, against the spec 5.3 target of 700 bytes per row
  plus 0.5 GB (1.2 GB at 1M): met. It is the same as S14's 624 at 768 dimensions: the working memory does not
  grow with the dimension. The truncated runs add exactly their working copy (n x m x 4 bytes).
- **The 5-D clustering layout is about as long as the kNN step** (121 to 145 s of epochs). Spec 5.2's interim
  rule (no stage slower than the kNN step) fails clearly at 512 and 256, and at full dimension it passes or
  fails by a few seconds from run to run (seed 2: 152.5 s against 146.2 s), as in S14 on x86. (Ruling R19, S20,
  dropped the interim rule in favour of measured times per preset: S20 section below.)
- **int8 is slower than full precision here, not faster**: 436.7 s against 349.7 s for full precision at
  the same code (`2a258ba`). Its kNN step takes 205.9 s against 143.7 s, and nearly all of the difference
  is the refinement pass (96.2 s against 38.6 s); the cell join itself (Neighbors 97.9 s against 94.4 s)
  costs about the same as in `f32`. The int8 copy saves memory only when the caller can drop the `f32`
  input; with the input in RAM, as here, the peak is 1.55 GB higher (heap 8.328 GB against 6.776 GB; peak
  RSS 8.66 GB against 7.14 GB). The planner does not choose int8 for this input (the full dimension fits);
  the run forced it, to measure it.
- Truncation saves only kNN time: 151.6 s at 1,536, 63.2 s at 512, 43.9 s at 256. The layouts and HDBSCAN
  do not depend on the dimension, so the whole run is 24% shorter at 512 and 31% at 256.

### kNN recall against exact, and against pynndescent

Recall at 15 on 2,000 evenly spaced rows against exact cosine neighbours (NumPy, all 1M rows; the truncated
runs against exact neighbours at their own dimension). `public graph` builds the same graph `topic_map`
builds (same plan, same seed).

| Run | Probes : refine passes | kNN s | Recall at 15 |
|---|---|---|---|
| Full, seed 1 (the plan's defaults) | 8 : 1 | 147.7 | **0.9272** |
| Full, seed 2 | 8 : 1 | 146.1 | 0.9255 |
| Truncated to 512 (against exact at 512) | 8 : 1 | 65.1 | 0.9332 |
| Truncated to 256 (against exact at 256) | 8 : 1 | 45.3 | 0.9249 |
| int8 working copy (against exact at full precision) | 8 : 1 | 202.7 | 0.9243 |
| Full | 16 : 1 | 251.4 | 0.9563 |
| Full | 4 : 1 | 105.9 | 0.8838 |
| Full | 2 : 1 | 83.5 | 0.8293 |
| Full | 2 : 0 | 45.8 | 0.7037 |
| Full | 8 : 2 | 178.2 | 0.9456 |
| Full | 4 : 2 | 126.7 | 0.9118 |
| Full | 2 : 2 | 109.7 | 0.8663 |
| pynndescent 0.8.0, `n_neighbors` 16 (cosine, `low_memory`, seeded) | | 76.8 | 0.9124 |
| pynndescent, `n_neighbors` 32 | | 88.6 | 0.9779 |
| pynndescent, `n_neighbors` 48 | | 140.2 | 0.9903 |

Load 2.8 to 7.8 throughout (the job itself). pynndescent's peak RSS was 10.2 to 11.9 GB (it copies and
normalises the 6.1 GB input; the memory-mapped input counts in RSS as page cache).

**This is the one bar the real data fails.** The defaults pass the spec 6.2 recall bar (0.90) with 0.927, but
on synthetic data (S14) the same defaults gave 0.9994. Real 1,536-d embeddings are much harder for the
partitioned search: the true neighbours of a row are spread over more cells than 8 probes reach, and one
refinement pass does not recover them. pynndescent's recall holds up, so at equal recall the crate is
slower: at 0.912 (pynndescent at 16, 76.8 s) the crate's best point is 4 probes with 2 refinement passes,
126.7 s at 0.9118, **1.65 times**; at the defaults' 0.927 it is about 1.8 times (pynndescent would need about
80 s there); at 0.956 (16 probes, 251.4 s) pynndescent reaches 0.978 in 88.6 s, **more than 2.8 times**. A
second refinement pass costs about as much recall per second as more probes (4 : 1 to 4 : 2 adds 0.028 in
21 s; 4 : 1 to 8 : 1 adds 0.043 in 42 s), so no setting of the two closes the gap.
Spec 5.4's bar is "no slower at equal recall", so this is **not met** on DBpedia. On S14's synthetic 1M x 768 it
was met (0.63 times at 0.99).

### HDBSCAN on the same 5-D layout

The 5-D layout of the seed-1 graph (`public graph --layout5`, 146.8 s), saved and clustered by all three with
`min_cluster_size` 100 and `min_samples` 10 (hdbscan's `min_samples` 9, since it does not count the point
itself). Agreement is the ARI with ours over all 1M rows, noise as one class.

| | Seconds | Clusters | Noise | ARI with ours (NMI) | Load |
|---|---|---|---|---|---|
| rzn_cluster (graph path) | 18.73 and 18.38 | 1,015 | 418,527 | | 7.1 to 7.9 |
| fast_hdbscan 0.3.4 | 11.09 | 1,010 | 420,374 | 0.932 (0.962) | 6.8 to 7.2 |
| hdbscan 0.8.44 | 62.54 | 1,061 | 427,650 | 0.840 (0.934) | 4.1 to 6.8 |

Ours is 0.30 times hdbscan (the bar is "no slower": **met**) and 1.66 times fast_hdbscan (recorded; within
the owner's 2 times). In S14 on the Mac ours was 0.71 to 0.76 times fast_hdbscan; on this box fast_hdbscan is
relatively faster.

Seeded umap-learn at 1M was not run (S14: it had not finished its spectral start after 94 minutes), so there
is no end-to-end Python time at 1M; at 200k it is below (arXiv).

### Full against int8, Matryoshka 512 and 256: agreement and the seed floor

Each run is compared with the full-dimension seed-1 run by the crate's `compare` (`public compare`) over all
1M rows: ARI with noise as one class, ARI over rows that are noise in neither run, and the Jaccard overlap of
each seed-1 cluster with its best match in the other run (mean, size-weighted mean, and the share of clusters
matched at 0.5 or more). kNN overlap is the mean share of a row's 15 neighbours that the two graphs share.
**The seed floor** is the same comparison between two full-dimension runs that differ only in the seed: a
reduced run inside it cannot be told apart from a reseed.

| Against full, seed 1 | ARI all rows | ARI clustered rows | Jaccard mean / weighted | Clusters matched at 0.5 | kNN overlap | Recall at 15 vs exact at 1,536 |
|---|---|---|---|---|---|---|
| **Full, seed 2 (the seed floor)** | **0.627** | **0.964** | 0.704 / 0.758 | 79.9% | **0.948** | 0.9255 |
| **int8 working copy** | **0.716** | **0.950** | 0.777 / 0.802 | 87.1% | **0.978** | 0.9243 |
| Matryoshka 512 | 0.559 | 0.938 | 0.646 / 0.693 | 73.8% | 0.767 | |
| Matryoshka 256 | 0.442 | 0.786 | 0.540 / 0.604 | 59.8% | 0.619 | |

- **int8 is inside the seed floor**: 97.8% of neighbours kept (against 94.8% between seeds), recall 0.924
  against 0.927, ARI 0.716 / 0.950 against the floor's 0.627 / 0.964, and 87% of clusters matched at 0.5
  or more. This repeats ruling R9's finding at 1M on another model. Its all-rows ARI is above the floor
  because it shares the seed with the reference run: only the data changed.
- **512 is just outside the seed floor, 256 well outside.** At 512 the clusters agree almost as well as a
  reseed on the clustered rows (0.938 against 0.964), but a quarter of the 15 neighbours change (0.767
  against 0.948) and the all-rows ARI falls from 0.627 to 0.559. This matches ruling R9 on EmbeddingGemma 2
  (512 "at the edge", 256 outside), now on a second model and at 1M.
- The seed floor is one pair of seeds; R9 used four. The all-rows ARI is low even between seeds because
  about 43% of the rows are noise and the noise/cluster boundary moves.

### With the crate's old default `min_cluster_size` 10

The same full-dimension run with `min_cluster_size` 10 and `min_samples` 10 (the crate's default before
ruling R12; run before the P1 merge, while the bench was being rebuilt beside it, so its time is not clean):
365.4 s, **7,566 clusters, 49.0% noise**, against 1,018 clusters and 44.2% noise at 100 / 10. R12's
scaling is what keeps the map at about a thousand topics at 1M.

### Example topics

From the full-dimension seed-1 run: for each of the 10 nodes of the top tree level, its largest cluster, with
the crate's c-TF-IDF keywords (top 8 of 10; title and text tokenised together, scikit-learn's English stop
words removed, terms in at least 20 documents) and the title of the cluster's first representative (the
member nearest the centroid). Sizes are rows; the node size is the top-level node's.

| Top node (rows) | Cluster (rows) | Keywords | Representative |
|---|---|---|---|
| 0 (83,191) | 51 (6,850) | josé, spanish, juan, mexican, manuel, carlos, president, portuguese | Manuel Caballero |
| 3 (78,303) | 71 (9,334) | parish, england, civil, village, miles, yorkshire, railway, hamlet | Stretton, East Staffordshire |
| 4 (75,607) | 112 (7,677) | musician, guitarist, songwriter, drummer, jazz, singer, band, vocalist | Brian Ray |
| 2 (68,909) | 52 (4,873) | arena, stadium, team, hockey, league, soccer, baseball, home | Milwaukee Mustangs (1994–2001) |
| 5 (66,769) | 68 (4,678) | licensed, channel, transmitter, radio, station, broadcasting, owned, digital | WOC (AM) |
| 7 (64,129) | 132 (5,628) | prefecture, km², persons, density, japan, estimated, chō, total | Shikishima, Yamanashi |
| 6 (39,799) | 123 (2,922) | mathematics, theorem, theory, algebra, algebraic, function, topology, graph | K-theory |
| 1 (37,008) | 23 (9,847) | film, directed, starring, comedy, stars, drama, screenplay, written | Touch (1997 film) |
| 9 (23,622) | 96 (11,305) | band, album, metal, released, rock, punk, vocals, studio | Anyone |
| 8 (21,008) | 156 (5,428) | plants, flowering, genus, plant, species, native, leaves, flowers | Gymnanthes |

The int8 run's picks share seven representatives with these (Manuel Caballero, Touch, K-theory, Milwaukee
Mustangs, Gymnanthes, Shikishima, Stretton) and add Australian suburbs and cricketers. The truncated runs find
the same kinds of topic: at 512 the same top-level picks include US politicians
(governor, republican, senator), software (programming, windows, java), English parishes, Japanese towns,
films and flowering plants; at 256, schools (school, college, students) and languages (language, spoken,
ethnic) appear among the largest. Cluster sizes run from 100 (the minimum) to 11,305, median 227.

## arXiv 2.25M x 768: clusters against the human categories

**All 2,254,000 rows were fitted.** The planner's default `fit_cap` (1,000,000, provisional until eval E3)
would fit 1M and place the rest; its memory estimate for a full fit was 1.6 GB of working memory within
14.4 GB available, so the run raised `fit_cap` to 2,254,000 (`public plan 2254000 768 --fit-cap 2254000`):

```
rule 1: 2254000 fitted rows, above 30000: partitioned kNN with 8 probes
rule 2: peak 1.6 GB within 14.4 GB available (16.4 GB RAM less 2.0 GB reserve); 600 bytes per fitted row (measured in S14)
rule 3: full dimension 768: no reduction (it fits)
rule 7: 2254000 fitted rows, above 5000: graph HDBSCAN
rule 8: estimated 661.3 s at 629 GFLOP/s (time constants measured in S14 on an M1 Pro)
```

HDBSCAN at the crate's default (ruling R12, merged in P1): `min_cluster_size` 100, `min_samples` 10. Code at
the P1 merge (`2a258ba`).

| Stage | Seconds |
|---|---|
| Read 6.9 GB / guards | 7.3 / 1.0 (928 exact duplicates collapsed, none excluded) |
| kNN (Partition / Neighbors / Refine) | 294.8 (14.8 / 210.9 / 69.1) |
| 2-D map | 213.7 |
| 5-D clustering space | 430.3 |
| HDBSCAN | 53.7 |
| Describe | 0.5 |
| **topic_map** | **993.0** (load 6.4 at the start, 4.9 at the end) |

Peak heap 8.342 GB = input 6.924 GB + working 1.418 GB, **629 bytes per row** (spec 5.3 target 700 x n +
0.5 GB = 2.08 GB: met). The planner's time was 1.5 times low (661 s against 993 s): the layout epochs slow
down per row as the arrays outgrow the cache (S14 saw the same at 5M). Result: **1,822 clusters, 60.7% noise**
(1,368,031 rows); cluster sizes 100 to 13,394, median 214.

### Scores

Labels: the archive (37 in these rows) and the first category (171). Two ways to treat HDBSCAN's noise:
**clustered rows only** (the 39.3% of rows in a cluster; the labels of noise rows are not used), and **noise
as one class** (every row; noise is one more predicted cluster). Tree levels label each clustered row with
its node; noise stays noise. The default tree has 50 and 10 nodes; a second tree was cut from the same
clusters at 171 and 37 nodes, the numbers of categories and archives (`public tree`, 0.34 s).

| Partition | Against | ARI clustered rows | NMI clustered rows | ARI noise one class | NMI noise one class |
|---|---|---|---|---|---|
| 1,822 clusters | archive | 0.022 | 0.397 | -0.001 | 0.253 |
| 1,822 clusters | category | 0.105 | 0.569 | 0.004 | 0.330 |
| Tree, 171 nodes | category | 0.189 | 0.566 | 0.006 | 0.305 |
| Tree, 50 nodes | category | 0.237 | 0.536 | 0.008 | 0.271 |
| Tree, 50 nodes | archive | 0.163 | 0.458 | 0.008 | 0.247 |
| Tree, 37 nodes | archive | 0.180 | 0.457 | 0.009 | 0.242 |
| Tree, 10 nodes | archive | **0.316** | 0.460 | 0.024 | 0.217 |
| Tree, 10 nodes | category | 0.140 | 0.430 | 0.010 | 0.198 |

How to read it:

- **NMI is the steadier measure here** (0.40 to 0.57 on clustered rows). ARI counts pairs, so it punishes a
  partition much finer than the labels (1,822 clusters against 37 archives scores 0.02 even if every cluster
  sat inside one archive) and rewards matching granularity: the best ARI against the archive is the
  10-node level (0.316), against the category the 50-node level (0.237).
- **With noise as one class both scores collapse** (ARI near 0): 61% of rows fall in one predicted class
  that spans every archive. Noise is not a topic; on this data HDBSCAN at R12's settings leaves most abstracts
  unassigned, and a map that must label every paper would need the noise placed (for example by `place`
  or a nearest-cluster vote), which this run did not do.
- The categories are not a topic gold standard: a paper's primary category is its author's choice, the
  archives overlap (math-ph and math, cond-mat and physics, cs.LG and stat.ML) and abstracts about the same
  method sit in different archives. The numbers below compare tools on the same labels rather than
  measuring an absolute.

### Against Python on a 200,000-row sample

A fixed-seed sample (NumPy `default_rng(18)`, 200,000 rows sorted, `public score.py sample`), the same file
for both sides. Python follows the owner's pipeline: pynndescent (16 neighbours, cosine), umap-learn 5-D
(`min_dist` 0) from that graph, then fast_hdbscan and hdbscan at the same R12 settings (67 / 10). The crate
runs its whole `topic_map` (which also builds the 2-D map and the tree; Python builds neither).

| | kNN s | 5-D layout s | HDBSCAN s | Total s | Clusters | Noise | ARI / NMI vs category (clustered rows) | ARI / NMI vs archive (clustered rows) |
|---|---|---|---|---|---|---|---|---|
| rzn_cluster `topic_map` | 10.4 | 12.0 | 2.2 | **34.3** (2-D map 9.6 included) | 309 | 55.7% | 0.257 / 0.611 | 0.071 / 0.456 |
| Python, umap-learn unseeded (8 threads) + fast_hdbscan | 4.6 | 46.3 | 1.0 | **51.8** | 255 | 53.3% | 0.388 / 0.620 | 0.139 / 0.475 |
| Python, umap-learn unseeded + hdbscan | 4.6 | 46.3 | 8.4 | 59.2 | 285 | 55.7% | 0.261 / 0.611 | 0.075 / 0.461 |
| Python, umap-learn seeded (`random_state` 1, so 1 thread) + fast_hdbscan | 6.0 | 152.6 | 1.0 | **159.6** | 262 | 52.1% | 0.385 / 0.615 | 0.133 / 0.469 |
| Python, umap-learn seeded + hdbscan | 6.0 | 152.6 | 7.9 | 166.5 | 243 | 45.4% | 0.305 / 0.612 | 0.482 / 0.511 |

Load 1.4 to 6.8. Python's peak RSS was 2.0 GB; the crate's heap 0.76 GB (input 0.61 GB). With noise as one
class all rows score ARI 0.008 (crate), 0.015 (fast_hdbscan), 0.007 (hdbscan) against the category.

- **Quality is on a par.** The crate's clusters score the same as hdbscan's on the same kind of layout (ARI
  0.257 against 0.261, NMI 0.611 both); fast_hdbscan's 255 clusters score higher on ARI (0.388) at the same
  NMI (0.620), because its partition is coarser (ARI rewards that, see above). How far ARI moves with the
  partition shows in hdbscan on the seeded layout: 243 clusters, archive ARI 0.482 against 0.075 on the
  unseeded one, at about the same NMI (0.511 against 0.461). Crate against Python fast_hdbscan: ARI 0.535
  (unseeded) and 0.545 (seeded) over all rows, 0.637 and 0.660 over rows clustered by both.
- **Speed.** End to end the crate takes 0.66 times the unseeded Python pipeline and 0.21 times the seeded
  one (the equal-quality comparison of spec 5.4, since only a seeded umap-learn run is reproducible), while
  also building the 2-D map. Its kNN step is 2.3 times pynndescent's (10.4 s against 4.6 s; recall not measured at 200k; S19 below measures both), as on
  DBpedia above. Its layout is 3.9 times faster than unseeded umap-learn.

## S19: kNN by NN-Descent, against pynndescent at matching recall

S18 found the kNN step the weak part on real data (above). S19 replaced the step's single refinement pass with
NN-Descent run to convergence on the crate's block kernel (`docs/ALGORITHMS.md`, part 4): a 2-probe cell search
gives each row a first list of `pool` neighbours, then rounds of local joins improve the lists until a round
changes fewer than 0.1% of the entries. Same box, same data, same truth (2,000 rows against exact), every job
alone; load 3 to 8 (the job itself). `public graph <data> <out> --probes 2 --refine 10 --pool P`; working heap
is the step's heap peak above the input (counting allocator). Spec 5.3's target at 1M rows is 700 bytes per row
plus 0.5 GB: **1.2 GB**.

### DBpedia 1M x 1,536

| Run | kNN s | Recall at 15 | Working heap GB | Meets 5.3 (1.2 GB) |
|---|---|---|---|---|
| Before: S18 defaults, 8 probes, 1 refinement pass | 147.7 | 0.9272 | | |
| Before: S15 defaults, 16 probes, 1 refinement pass | 251.4 | 0.9563 | | |
| S19, cell search only (`refine` 0) | 38.1 | 0.7037 | 0.441 | yes |
| S19, pool 40 | 122.2 | 0.9642 | 0.809 | yes |
| S19, pool 48 | 141.9 | 0.9733 | 0.912 | yes |
| S19, pool 56 | 169.7 | 0.9795 | 1.079 | yes |
| **S19, pool 64 (the default)** | **184.6 to 192.8** (three runs) | **0.9843** | **1.190** | **yes** (whole `topic_map`: 1.194 GB) |
| S19, pool 72 | 218.8 | 0.9874 | 1.444 | no |
| S19, pool 80 | 246.1 and 248.5 | **0.9912** | 1.572 | no |
| int8 working copy, pool 48 (against exact at full precision) | 172.4 | 0.9684 | 0.912 above the 1.536 GB copy | |
| int8 working copy, cell search only | 43.9 | 0.7048 | | |
| int8 working copy, pool 64 (the default) | 230.4 | 0.9812 | 1.190 above the copy | |

pynndescent 0.8.0 rerun on the same box the same evening (cosine, `low_memory`, seeded; `score.py pynndescent`):

| `n_neighbors` | Seconds | Recall at 15 | Peak RSS GB |
|---|---|---|---|
| 16 | 35.6 | 0.9124 | 10.09 |
| 24 | 53.9 | 0.9614 | 10.46 |
| 32 | 79.8 | 0.9779 | 10.86 |
| 40 | 106.4 | 0.9863 | 11.26 |
| 48 | 131.6 | 0.9903 | 11.68 |

S18's pynndescent times (76.8 s at 16, 88.6 s at 32, 140.2 s at 48) were slower; the input was not yet in the
page cache. The ratios below use the faster rerun.

### arXiv 200k x 768 (the S18 sample)

| Run | kNN s | Recall at 15 | Working heap GB |
|---|---|---|---|
| Before: S18 defaults, 8 probes, 1 refinement pass | 9.9 to 11.1 | 0.9516 | |
| S19, cell search only | 2.8 | 0.6966 | 0.140 |
| S19, pool 32 | 9.4 | 0.9763 | 0.197 |
| S19, pool 48 | 15.0 | 0.9911 | 0.255 |
| **S19, pool 64 (the default)** | **19.7** | **0.9962** | 0.313 |
| pynndescent, `n_neighbors` 16 | 4.6 | 0.9171 | (RSS 1.35) |
| pynndescent, 24 | 6.9 | 0.9700 | (1.47) |
| pynndescent, 32 | 8.8 | 0.9847 | (1.61) |
| pynndescent, 40 | 11.3 | 0.9926 | (1.72) |
| pynndescent, 48 | 14.1 | 0.9963 | (1.87) |

### Results

- **Recall at the default.** On arXiv 200k the default (pool 64) reaches 0.996, above eval E2's 0.99 target.
  **On DBpedia it does not: 0.984 against 0.99.** DBpedia reaches 0.99 at pool 80 (0.991), at 1.57 GB, about
  1,600 bytes per row, which is over spec 5.3's memory target. The default is the largest pool that keeps to
  the memory target (kept for the default during S19); the owner rules between the recall target and the
  memory target.
- **Against before.** At the same time as S18's default (148 s) recall goes from 0.927 to 0.973 (pool 48); the
  default reaches 0.984 in about 190 s, against 0.956 in 251 s for S15's 16 probes. The whole `topic_map` at
  the default takes 374.8 s (S18: 349.7 and 376.2 s; the planner estimated 416 s) with a working peak of 1.194
  GB, inside spec 5.3, and finds 997 clusters (S18: 1,015 to 1,018); HDBSCAN, with its own kNN, now takes 9.9 s
  instead of about 19 s (`docs/PERFORMANCE.md`, S19).
- **Spec 5.4's bar ("no slower at equal recall") still fails on DBpedia, by about 1.9 times**: 141.9 s at 0.973
  against about 72.6 s for pynndescent (between its 24 and 32 neighbours); about 190 s at 0.984 against about
  100 s; 246.1 s at 0.991 against 131.6 s at 0.990. **On arXiv 200k it fails by 1.2 to 1.4 times**: 9.4 s at
  0.976 against about 7.7 s; 15.0 s at 0.991 against about 10.9 s; 19.7 s at 0.996 against 14.1 s. (pynndescent
  times between its measured points are linear interpolations.)
- **Why the gap remains.** The local joins are bound by memory traffic, not arithmetic: each joins about `pool`
  rows gathered from all over the input, 6 KB each at 1,536 dimensions. pynndescent runs its early descent
  phases on an 8-bit copy of the rows (`progressive_build`, from 512 dimensions up), a quarter of the traffic;
  its peak RSS is 10 to 12 GB at 1M (it also copies the input). The crate's memory budget has no room for a
  second copy beside the caller's input. Where the copy is the planner's own choice (the int8 working copy) the
  kernel still works in `f32`, de-quantising each gathered block, so it is not faster.
- **int8 refinement time.** At the default pool 64 the descent on the int8 copy takes about 187 s against about
  150 s in `f32` (kNN step less its cell search: 230.4 - 43.9 and 188 - 38.1), **1.24 times**; at pool 48, 128 s
  against 104 s, the same ratio. In S18 the refinement pass was 2.5 times slower on int8 (96.2 s against 39 s),
  because it de-quantised one row per distance; the descent de-quantises each gathered block once. Recall on
  int8 is 0.981 against 0.984 at pool 64 (0.968 against 0.973 at 48), against exact at full precision.
- **Time against pool** grows a little slower than the pool squared (48 to 80: 1.73 times the time for 2.8 times
  the square). **Working memory** is 18.6 to 20.2 bytes per row and pool entry between pools 40 and 80, not
  smoothly (64 to 72 adds 254 MB, 72 to 80 adds 128 MB), so the planner counts 21 (`PlanLimits::pool_bytes`):
  1,344 bytes per row at the default against 1,190 measured, and never below a measured pool.

## S20: presets, 1-bit and int8 codes, against pynndescent at matching recall

Ruling R16 asks for three presets with recall targets at 15 against exact search: **Draft** (the default) 0.85 to
0.90, **Standard** 0.95 to 0.98, **Thorough** 0.99 or more. S20 builds them on compressed codes (`docs/ALGORITHMS.md`,
part 4): 1-bit codes for Draft and Standard on rows of 1,024 values or more (full rows below), int8 codes for
Thorough, each list re-ranked on the full rows. A different box from S18 and S19: a Hetzner cx43 of the same type
(8 vCPU AMD EPYC, 16 GB), rented on 11 Dec 2026, **about 1.5 to 1.6 times slower** than the S19 box (pynndescent at
16 neighbours on DBpedia: 57.4 s here, 35.6 s there; the S19 default's kNN step inside `topic_map`: 273.7 s against
183.4 s), so
every number in this section, ours and pynndescent's, was measured here and only these are compared. Every job ran
alone as a `systemd-run` unit; load 5 to 8 (the job itself). Truth, recall and pynndescent as in S19
(`score.py`): 2,000 rows against exact search on the full rows.

Columns. **Bytes/row searched**: what the kNN step compares per row (the full row in `f32`, or its codes).
**kNN time**: `public graph`, the step alone. **topic_map time**: `public map`, the whole run. **ARI**: `compare`
against the reference run named in the column, all rows (noise as one class) / rows clustered in both.
**Working heap**: the kNN step's heap peak above the input (counting allocator); for pynndescent its peak RSS,
which includes the 6.1 GB input. Spec 5.3's working-memory target at 1M rows is 1.2 GB (700 bytes per row plus
0.5 GB).

### Per preset, DBpedia 1M x 1,536

The reference for ARI is `Thorough` (seed 1); the seed floor is `Thorough` against itself at seed 2. "Before" is
`main` at `4dc19c8` (S19 defaults: full rows, pool 64, 200 epochs); its recall is S19's (the graph is the same
bytes on any machine). The `Draft` rows are at R19a's epochs (2-D map 80, clustering space 200) unless marked.

| Setup | Bytes/row searched | kNN time (s) | Recall@15 vs full-1536 truth | topic_map time (s) | ARI all / clustered vs Thorough | Working heap (GB) |
|---|---|---|---|---|---|---|
| Before: S19 defaults (`main`) | 6,144 | 273.7 (in `topic_map`) | 0.9843 | 597.2 | 0.770 / 0.957 | 1.194 |
| **Draft** (1-bit, bits_pool 32) | 196 | **45.3** | **0.8930** | **288.0** | 0.620 / 0.915 | 0.803 |
| Draft, clustering space at 125 epochs | 196 | 45.3 | 0.8930 | 227.6 | 0.584 / 0.923 | 0.803 |
| Draft, 80 epochs for both layouts (R19 before R19a) | 196 | 45.3 | 0.8930 | 197.7 | 0.538 / 0.913 | 0.803 |
| **Standard** (1-bit, bits_pool 50) | 196 | **68.5** | **0.9533** | **393.6** | 0.694 / 0.942 | 1.174 |
| **Thorough** (int8, pool 80, re-rank 32) | 1,544 | **192.0** | **0.9914** | **496.0** | reference | 3.172 |
| Seed floor: Thorough, seed 2 against seed 1 | 1,544 | | | 509.2 | **0.706 / 0.966** | |
| pynndescent, `n_neighbors` 16 | 6,144 | 57.4 | 0.9124 | | | 10.10 (RSS) |
| pynndescent, 24 | 6,144 | 96.6 | 0.9614 | | | 10.47 (RSS) |
| pynndescent, 32 | 6,144 | 130.4 | 0.9779 | | | 10.86 (RSS) |
| pynndescent, 48 | 6,144 | 214.7 | 0.9903 | | | 11.66 (RSS) |

### Per preset, arXiv 200k x 768

Below 1,024 values the presets compare full rows: `Draft` with pool 16, `Standard` with pool 24; `Thorough` uses
int8 codes from 256 values.

| Setup | Bytes/row searched | kNN time (s) | Recall@15 vs full-768 truth | topic_map time (s) | ARI all / clustered vs Thorough | Working heap (GB) |
|---|---|---|---|---|---|---|
| Before: S19 defaults (`main`) | 3,072 | 29.1 (in `topic_map`) | 0.9962 | 67.1 | 0.788 / 0.966 | 0.315 |
| **Draft** (full rows, pool 16) | 3,072 | **8.5** | **0.8906** | **41.8** | 0.646 / 0.940 | 0.079 |
| Draft, seed 2 | 3,072 | | | 35.0 | 0.593 / 0.896 | |
| Draft, seed 3: one cluster holds 7.3% of the rows | 3,072 | | | 34.3 | 0.553 / 0.670 | |
| Draft, clustering space at 125 epochs, seeds 1 / 2 / 3 (seed 1: one cluster of 6.8%; seed 3: **2 clusters, 0% noise**) | 3,072 | | | 27.4 / 28.2 / 33.5 | 0.551 / 0.658, 0.597 / 0.932, 0.002 / 0.000 | |
| Draft, 80 epochs for both layouts (R19 before R19a): **2 clusters, 0% noise** | 3,072 | 8.5 | 0.8906 | 26.0 | 0.002 / 0.000 | 0.079 |
| **Standard** (full rows, pool 24) | 3,072 | **11.1** | **0.9510** | **46.6** | 0.709 / 0.954 | 0.092 |
| **Thorough** (int8, pool 80, re-rank 32) | 776 | **23.5** | **0.9983** | **61.7** | reference | 0.614 |
| Seed floor: Thorough, seed 2 against seed 1 | 776 | | | 62.4 | **0.695 / 0.950** | |
| pynndescent, `n_neighbors` 16 | 3,072 | 6.9 | 0.9175 | | | 2.00 (RSS) |
| pynndescent, 24 | 3,072 | 9.6 | 0.9692 | | | 2.13 (RSS) |
| pynndescent, 32 | 3,072 | 13.7 | 0.9857 | | | 2.24 (RSS) |
| pynndescent, 48 | 3,072 | 24.2 | 0.9966 | | | 2.45 (RSS) |

### Does the clustering collapse at 200 epochs?

R19a first gave `Draft`'s clustering space 125 epochs; it moved to 200 when one arXiv seed in three still
collapsed (`docs/ALGORITHMS.md`, layout parameters: the cause is a flip in excess-of-mass selection, not the
layout). Every finished `topic_map` run of S20 whose clustering space had 200 epochs, without new runs for this
count (clusters; share of all rows in the largest cluster):

| Set | Runs at 200 clustering-space epochs | Collapsed to 2 clusters | One cluster over 5% of the rows |
|---|---|---|---|
| arXiv 200k | `Standard` seed 1 (305; 1.6%), `Thorough` seeds 1 and 2 (303, 298; 1.5%, 1.4%), S19 defaults (321; 1.6%), `Draft`'s kNN seeds 1, 2, 3 (324, 317, 290; 1.5%, 1.3%, **7.3%**) | 0 of 7 | 1 of 7 (`Draft`, seed 3) |
| DBpedia 1M | `Standard` (1,008; 1.6%), `Thorough` seeds 1 and 2 (1,018, 1,007; 0.8%, 0.8%), S19 defaults (997; 1.2%), `Draft` (1,049; 1.4%) | 0 of 5 | 0 of 5 |

No run at 200 epochs collapsed. The partial flip (a cluster of about 7% of the rows that `Thorough` splits into
many) hit one of the seven arXiv runs, a `Draft` one; it is the same comparison lower in the tree and the same
size (6.8 to 7.3%) as at 120 to 150 epochs. `Standard` and `Thorough` showed neither, but on four arXiv and four
DBpedia runs, which cannot rule it out. At 80 epochs DBpedia did not collapse in any of six runs (`Draft` and the
five Matryoshka rows below, which used 80); arXiv collapsed in all four.

### Against pynndescent at matching recall

pynndescent's time at a preset's recall is interpolated linearly between its two nearest measured points (12, 16,
24, 32, 40 and 48 neighbours; 12 gave 0.698 in 41.3 s on DBpedia, 40 gave 0.9863 in 148.7 s on DBpedia and 0.993
in 18.8 s on arXiv).

| Preset | DBpedia: ours / pynndescent at the same recall | Faster? | arXiv: ours / pynndescent | Faster? |
|---|---|---|---|---|
| Draft | 45.3 s / about 56 s at 0.893 | **yes, 1.24 times** | 8.5 s at 0.891 / 6.9 s at 0.918 (its 16; 12 was not timed cleanly) | **no, at least 1.24 times slower** |
| Standard | 68.5 s / about 90 s at 0.953 | **yes, 1.32 times** | 11.1 s / about 8.6 s at 0.951 | **no, 1.29 times slower** |
| Thorough | 192.0 s at 0.9914 / more than 214.7 s (its 48 reaches 0.9903) | **yes, at least 1.12 times** | 23.5 s at 0.998 / beyond pynndescent's 48 (0.9966 in 24.2 s) | **yes** (higher recall in less time) |

- **On 1,536-d DBpedia every preset is faster than pynndescent at matching recall**, the first time this crate's
  kNN step is (S19's took about 1.9 times pynndescent's time). 1-bit codes are 196 bytes per row against
  6,144: the descent's gathers shrink 31 times, and a comparison is 24 popcounts.
- **On 768-d arXiv, Draft and Standard are slower than pynndescent at matching recall: about 25 to 30%.**
  Below 1,024 values the presets compare full rows (1-bit codes stall there, `docs/ALGORITHMS.md`), which is
  S19's descent at a smaller pool. At S19's pools of 32 and 48 on this box the gap is 21 to 22% (13.6 s against
  about 11.3 s at 0.976; 22.3 s against about 18.3 s at 0.992). Thorough's int8 codes are faster than pynndescent
  here.
- **Int8 needed its own kernel.** The first int8 path (sign-extend to 16 bits, auto-vectorised) was slower than
  `f32`: Thorough's settings took 426 s on DBpedia. The AVX2 kernel (unsigned-by-signed byte multiply-add, four
  rows per load of the query, exact integers) took the cell search from 90 to 20 s and the descent at pool 64 from
  229 to 113 s; Thorough now takes 192 s.
- **Standard's working heap is 1.174 GB, inside 1.2 GB.** The planner estimates 1,246 bytes per row (21 per
  pool entry, S19's largest measured, plus the whole 196 bytes of codes): 4% over, so its rule 2 note overstates
  Standard. `bits_pool` 52 measured 1.201 GB, over the target; 50 is the largest pool inside it.
- **Thorough exceeds spec 5.3, as ruling R17 allows**: 3.17 GB above the input (int8 codes 1.54 GB, lists of 80).
  The planner counts 3,224 bytes per row and says so; with less than about 5 GB free it falls back to Standard's
  settings.

### Matryoshka 768 and 512 with 1-bit codes

`text-embedding-3-large` is Matryoshka-trained: its first 512 values are themselves an embedding (S18 measured
the 512 and 256 cuts), and so are its first 768. Six ways to search DBpedia 1M, every recall against exact neighbours **on the full 1,536
values** (the same truth as above), so what a cut loses shows. All at `Draft`'s kNN settings (pool 32) and, for
the `topic_map` columns, `Draft`'s layouts as first measured (80 epochs for both layouts, the same for every row;
none of them collapsed).
ARI against row 1; the seed floor is row 1 against itself at seed 2. Working heap: the kNN step's, above the
input and (rows 3, 4 and 6) above the cut copy the run keeps beside the input (2.05 GB at 512 values, 3.07 GB at
768). Row 6 was added later (S20b, owner's request) with the same binary and settings; it sets 1-bit codes
explicitly (`bits_min_dim` 768), since the presets search rows under 1,024 values in full.

| Setup | Bytes/row searched | kNN time (s) | Recall@15 vs full-1536 truth | topic_map time (s) | ARI all / clustered vs full f32 | Working heap (GB) |
|---|---|---|---|---|---|---|
| 1. Full 1,536, `f32` (reference) | 6,144 | 126.4 | 0.9525 | 270.4 | reference | 0.606 |
| Seed floor: row 1, seed 2 against seed 1 | 6,144 | | | 275.3 | **0.601 / 0.899** | |
| 2. Full 1,536, 1-bit codes, re-rank on 1,536 (`Draft`) | 196 | 45.3 | 0.8930 | 197.7 | 0.660 / 0.960 | 0.803 |
| 3. Matryoshka 512, `f32` (cut and renormalised) | 2,048 | 63.7 + 1.4 cut | 0.7654 | 202.0 | 0.546 / 0.905 | 0.600 + 2.05 copy |
| 4. Matryoshka 512, 1-bit codes, re-rank on 512 | 68 | 32.4 + 1.3 cut | 0.6685 | 171.6 | 0.506 / 0.826 | 0.669 + 2.05 copy |
| 5. 1-bit codes of the 512 prefix, re-rank on the full 1,536 (`code_dims` 512) | 68 | 35.0 | 0.6974 | 176.7 | 0.555 / 0.919 | 0.677 |
| 6. Matryoshka 768, 1-bit codes, re-rank on 768 | 100 | 33.0 + 1.9 cut | 0.7565 | 194.5 | 0.560 / 0.858 | 0.703 + 3.07 copy |

- **The cut costs more neighbours than the codes do.** 1-bit codes of all 1,536 values keep 0.893 of the true
  neighbours; the 512 cut keeps 0.765 even in `f32`, and 0.67 to 0.70 with 1-bit codes. The 768 cut with 1-bit
  codes keeps 0.757, about what the 512 cut keeps in `f32`, in the same kNN time as row 4 (33 s): half the bits of
  row 2 lose 0.14 of the recall and save 12 s. Row 5 re-ranks on the
  full rows but still finds only 0.697: the candidates the 512-value codes bring are the wrong ones, and re-ranking
  cannot add a neighbour that is not in the pool.
- **Row 2 is the best trade here**: faster than rows 1 and 3, closer to exact than rows 3 to 5, and its clusters
  agree with row 1's above the seed floor (0.660 against 0.601), while rows 3 to 6 fall below it (0.51 to 0.56). Rows 4 and 5
  save 10 to 13 s of kNN over row 2 for a quarter fewer true neighbours. Row 5 needed one new setting
  (`KnnParams::code_dims`).

## S21: a guard against one cluster taking the rows (`max_cluster_size`)

R19a found that excess of mass can keep one cluster for nearly all rows: on arXiv 200k the condensed tree's
root first splits into a 191-row island and the other 199,809 rows, and when that large child's own stability
beats the best selection inside it, the whole set stays one cluster (2 clusters, no noise). The `hdbscan`
library does the same on the same layouts. Ruling R21 asked for the library's selection options (now in
`HdbscanParams`, `docs/ALGORITHMS.md` part 7) and a default guard in `topic_map`; R22 says to choose it by how
useful the clusters are. Candidates: `max_cluster_size` as a share of the clustered rows (5, 10, 20 and 30% everywhere; 3% on the
parenting set; 15, 25, 40 and 50% on the collapsed and the smallest layouts), `cluster_selection_epsilon` (0.1
and 0.2, distances in the 5-D clustering space, where the median distance to the 10th neighbour is about 0.1),
and 10% with epsilon 0.1 (not shown: the same as epsilon 0.1 except where it ended a collapse).

**Method.** The guard only changes HDBSCAN, so each run builds the clustering space once, the way `topic_map`
builds it (`public graph --layout5`: the preset's kNN graph and 5-D layout, `min_dist` 0, at the run's seed),
and clusters it once per candidate (`public select`, HDBSCAN at the defaults of ruling R12: `min_cluster_size`
67 at 200k, 100 at 1M, 54 at 163k; `min_samples` 10). Seed agreement is the mean ARI over every pair of a
group's seeds, on all rows with noise as one class and on rows clustered in both; arXiv adds ARI and NMI
against each paper's first category on its clustered rows (`benches/public/score.py labels`). The x86 box of
the sections above (8 cores), 11 Dec 2026, code at branch `clu-s21`; the parenting set on the M1 Pro (4 threads,
`nice 19`). The guard is then confirmed through `topic_map` end to end (`public map --max-share`).

Columns: clusters, noise and the largest cluster's share of all rows are ranges over the group's seeds;
"Collapsed" counts runs with 2 clusters or fewer; seed ARI is the mean over the seed pairs; category ARI and NMI
are means over the runs. Shares are of the clustered rows (`max_cluster_size` = share x rows, rounded up).

### arXiv 200k (seeds 1, 2, 3 per row; the epoch rows are `Draft` with its clustering space cut to that count)

| Runs | Guard | Clusters | Noise | Largest | Collapsed | Seed ARI all | Seed ARI clustered | Category ARI | Category NMI |
|---|---|---|---|---|---|---|---|---|---|
| Draft, 80 epochs | off | 2 to 278 | 0.0 to 56.2% | 4.3 to 99.9% | 1 of 3 | 0.188 | 0.321 | 0.272 | 0.416 |
| Draft, 80 epochs | 5% | 262 to 278 | 54.7 to 56.2% | 3.4 to 4.5% | 0 of 3 | 0.543 | 0.813 | 0.370 | 0.624 |
| Draft, 80 epochs | 10 to 30% | 237 to 278 | 50.8 to 56.2% | 4.3 to 9.1% | 0 of 3 | 0.495 | 0.681 | 0.345 | 0.619 |
| Draft, 80 epochs | epsilon 0.1 | 2 to 263 | 0.0 to 54.8% | 4.3 to 99.9% | 1 of 3 | 0.194 | 0.321 | 0.273 | 0.418 |
| Draft, 80 epochs | epsilon 0.2 | 2 to 48 | 0.0 to 21.3% | 49.5 to 99.9% | 1 of 3 | 0.105 | 0.076 | 0.012 | 0.117 |
| Draft, 100 epochs | off | 259 to 284 | 52.3 to 55.6% | 1.6 to 6.7% | 0 of 3 | 0.540 | 0.694 | 0.336 | 0.620 |
| Draft, 100 epochs | 5% | 277 to 284 | 55.1 to 55.6% | 1.6 to 4.1% | 0 of 3 | 0.560 | 0.791 | 0.314 | 0.620 |
| Draft, 100 epochs | 10 to 30% | 259 to 284 | 52.3 to 55.6% | 1.6 to 6.7% | 0 of 3 | 0.540 | 0.694 | 0.336 | 0.620 |
| Draft, 100 epochs | epsilon 0.1 | 245 to 259 | 50.9 to 53.2% | 2.9 to 6.7% | 0 of 3 | 0.576 | 0.778 | 0.358 | 0.624 |
| Draft, 100 epochs | epsilon 0.2 | 43 to 44 | 18.1 to 18.6% | 52.2 to 76.8% | 0 of 3 | 0.443 | 0.427 | 0.021 | 0.195 |
| Draft, 125 epochs | off | 2 to 300 | 0.0 to 54.7% | 1.4 to 99.9% | 1 of 3 | 0.181 | 0.186 | 0.213 | 0.409 |
| Draft, 125 epochs | 5% | 291 to 302 | 54.1 to 55.4% | 1.4 to 3.5% | 0 of 3 | 0.592 | 0.860 | 0.271 | 0.613 |
| Draft, 125 epochs | 10 to 30% | 271 to 302 | 51.1 to 55.4% | 1.4 to 6.7% | 0 of 3 | 0.565 | 0.707 | 0.305 | 0.613 |
| Draft, 125 epochs | epsilon 0.1 | 2 to 262 | 0.0 to 51.4% | 3.1 to 99.9% | 1 of 3 | 0.196 | 0.239 | 0.235 | 0.412 |
| Draft, 125 epochs | epsilon 0.2 | 2 to 39 | 0.0 to 16.3% | 80.0 to 99.9% | 1 of 3 | 0.217 | 0.328 | 0.001 | 0.036 |
| Draft (200 epochs) | off | 303 to 319 | 52.0 to 54.2% | 1.5 to 1.7% | 0 of 3 | 0.593 | 0.925 | 0.257 | 0.608 |
| Draft (200 epochs) | 5% | 303 to 319 | 52.0 to 54.2% | 1.5 to 1.7% | 0 of 3 | 0.593 | 0.925 | 0.257 | 0.608 |
| Draft (200 epochs) | 10 to 30% | 303 to 319 | 52.0 to 54.2% | 1.5 to 1.7% | 0 of 3 | 0.593 | 0.925 | 0.257 | 0.608 |
| Draft (200 epochs) | epsilon 0.1 | 236 to 240 | 46.7 to 48.0% | 3.4 to 4.9% | 0 of 3 | 0.617 | 0.860 | 0.332 | 0.611 |
| Draft (200 epochs) | epsilon 0.2 | 32 to 35 | 11.9 to 13.0% | 62.4 to 84.4% | 0 of 3 | 0.395 | 0.339 | 0.009 | 0.110 |
| Standard | off | 274 to 305 | 52.1 to 56.8% | 1.5 to 7.0% | 0 of 3 | 0.622 | 0.736 | 0.305 | 0.616 |
| Standard | 5% | 292 to 305 | 55.2 to 56.8% | 1.5 to 1.5% | 0 of 3 | 0.658 | 0.931 | 0.267 | 0.616 |
| Standard | 10 to 30% | 274 to 305 | 52.1 to 56.8% | 1.5 to 7.0% | 0 of 3 | 0.622 | 0.736 | 0.305 | 0.616 |
| Standard | epsilon 0.1 | 221 to 241 | 46.8 to 49.4% | 3.4 to 7.0% | 0 of 3 | 0.666 | 0.777 | 0.348 | 0.618 |
| Standard | epsilon 0.2 | 25 to 28 | 11.9 to 13.4% | 83.8 to 85.5% | 0 of 3 | 0.713 | 0.948 | 0.001 | 0.040 |
| Thorough | off | 280 to 296 | 52.7 to 56.4% | 1.5 to 7.0% | 0 of 3 | 0.679 | 0.766 | 0.314 | 0.620 |
| Thorough | 5% | 294 to 300 | 55.5 to 56.4% | 1.5 to 1.6% | 0 of 3 | 0.717 | 0.955 | 0.276 | 0.620 |
| Thorough | 10 to 30% | 280 to 296 | 52.7 to 56.4% | 1.5 to 7.0% | 0 of 3 | 0.679 | 0.766 | 0.314 | 0.620 |
| Thorough | epsilon 0.1 | 222 to 229 | 48.4 to 50.2% | 3.2 to 7.0% | 0 of 3 | 0.706 | 0.844 | 0.354 | 0.623 |
| Thorough | epsilon 0.2 | 24 to 31 | 13.3 to 13.5% | 83.6 to 83.9% | 0 of 3 | 0.797 | 0.912 | 0.001 | 0.041 |

"10 to 30%" is one row because 10, 20 and 30% gave identical labels on every run; 15, 25, 40 and 50% gave the
same clusters again on the two collapsed layouts (80 epochs seed 1: 237 clusters, largest 9.1%; 125 epochs
seed 3: 302 clusters, largest 1.6%).

- **Any share cap from 5 to 50% ends the collapse**, at every seed and epoch count tried: the 2-cluster runs (80
  epochs seed 1, 125 epochs seed 3) become 237 and 302 clusters with ordinary noise (51 and 55%) and category
  NMI 0.61, like the runs that never collapsed. Epsilon does not: it only merges clusters upward, so both
  collapsed runs stay collapsed at 0.1 and 0.2.
- **5% also removes a partial flip** that 10 to 50% keep. Five of the sixteen 200k runs that did not collapse
  keep one cluster of 5.6 to 7.0% of the rows (about 14,000 papers, 55% `hep-ph`, 16% `nucl-th`, 11% `hep-ex`);
  the other runs, and the 5% cap, split the same rows into about 20 clusters (nuclear theory, detectors, several
  `hep-ph` subjects) with 45% of them noise. Agreement between seeds rises (rows clustered in both: `Standard`
  0.736 to 0.931, `Thorough` 0.766 to 0.955) and category NMI is unchanged (0.616, 0.620); category ARI falls
  (0.305 to 0.267, 0.314 to 0.276) because ARI favours one large cluster where one large category (`hep-ph`,
  5.5% of rows) exists, and noise rises by about 3 points in those runs.
- **Epsilon trades clusters for noise and does not carry across sets.** 0.1 cut about a fifth of arXiv's
  clusters and half of DBpedia's (below), with more agreement between seeds on all rows and less on clustered
  rows; 0.2 left one cluster with 50 to 85% of the rows everywhere.

### DBpedia 1M (seeds 1 and 2)

| Runs | Guard | Clusters | Noise | Largest | Collapsed | Seed ARI all | Seed ARI clustered |
|---|---|---|---|---|---|---|---|
| DBpedia, Draft | off; 5, 10, 20% (same) | 1043 to 1058 | 44.1 to 44.5% | 1.5 to 1.6% | 0 of 2 | 0.599 | 0.955 |
| DBpedia, Draft | epsilon 0.1 | 502 to 513 | 21.8 to 22.7% | 9.8 to 10.1% | 0 of 2 | 0.637 | 0.892 |
| DBpedia, Draft | epsilon 0.2 | 213 | 5.4 to 5.6% | 63.0 to 63.3% | 0 of 2 | 0.849 | 0.915 |
| DBpedia, Standard | off; 5, 10, 20% (same) | 1014 to 1023 | 45.2 to 45.5% | 1.5 to 1.6% | 0 of 2 | 0.658 | 0.970 |
| DBpedia, Standard | epsilon 0.1 | 514 to 515 | 24.0 to 24.3% | 8.7 to 9.1% | 0 of 2 | 0.681 | 0.894 |
| DBpedia, Standard | epsilon 0.2 | 203 to 207 | 5.8 to 5.9% | 63.7 to 63.9% | 0 of 2 | 0.915 | 0.977 |
| DBpedia, Thorough | off; 5, 10, 20% (same) | 1023 to 1032 | 46.7 to 47.1% | 0.9 to 1.8% | 0 of 2 | 0.668 | 0.934 |
| DBpedia, Thorough | epsilon 0.1 | 523 to 531 | 25.2 to 25.9% | 9.3 to 10.7% | 0 of 2 | 0.699 | 0.806 |
| DBpedia, Thorough | epsilon 0.2 | 222 | 6.4 to 6.4% | 63.2 to 63.4% | 0 of 2 | 0.929 | 0.979 |

No cap from 5 to 20% changed a label: the largest cluster is 0.9 to 1.8% of the rows.

### Parenting questions, 163k (private; EmbeddingGemma 2; M1 Pro)

| Runs | Guard | Clusters | Noise | Largest | Collapsed | Seed ARI all | Seed ARI clustered |
|---|---|---|---|---|---|---|---|
| Parenting, Draft | off; 5, 10, 20% (same) | 468 to 486 | 27.0 to 28.2% | 3.3 to 3.4% | 0 of 3 | 0.556 | 0.923 |
| Parenting, Draft | 3% | 479 to 494 | 28.2 to 29.3% | 2.1 to 2.2% | 0 of 3 | 0.545 | 0.905 |
| Parenting, Draft | epsilon 0.1 | 406 to 429 | 23.3 to 24.1% | 3.3 to 3.4% | 0 of 3 | 0.610 | 0.939 |
| Parenting, Standard | off; 5, 10, 20% (same) | 459 to 472 | 27.2 to 27.5% | 3.3 to 3.4% | 0 of 2 | 0.638 | 0.946 |
| Parenting, Standard | 3% | 469 to 482 | 28.5 to 28.9% | 2.1 to 2.4% | 0 of 2 | 0.631 | 0.934 |
| Parenting, Thorough | off; 5, 10, 20% (same) | 476 to 489 | 28.9 to 29.7% | 3.4 to 3.4% | 0 of 2 | 0.701 | 0.971 |
| Parenting, Thorough | 3% | 483 to 498 | 30.0 to 31.0% | 2.0 to 2.1% | 0 of 2 | 0.689 | 0.961 |

5 to 20% changed nothing (the largest cluster, 3.4%, is the same in every seed). 3% splits it and costs 1 to 2
points of agreement between seeds and 1 point of noise.

### Small sets: arXiv samples of 20,000 and 5,000 rows (seed 18 samples, `Draft`, seeds 1 to 3)

At these sizes `min_cluster_size` is 10 (ruling R12), so clusters are small and a share cap bites earlier.

| Runs | Guard | Clusters | Noise | Largest | Collapsed | Seed ARI all | Seed ARI clustered | Category ARI | Category NMI |
|---|---|---|---|---|---|---|---|---|---|
| arXiv 20k, Draft | off; 10, 20, 30% (same) | 188 to 192 | 47.8 to 50.9% | 2.3 to 6.7% | 0 of 3 | 0.551 | 0.797 | 0.240 | 0.623 |
| arXiv 20k, Draft | 5% | 188 to 194 | 49.9 to 50.9% | 2.1 to 2.4% | 0 of 3 | 0.579 | 0.866 | 0.262 | 0.627 |
| arXiv 5k, Draft | off; 15 to 50% (same) | 54 to 61 | 37.9 to 39.6% | 12.4% | 0 of 3 | 0.676 | 0.980 | 0.281 | 0.629 |
| arXiv 5k, Draft | 10% | 64 to 71 | 43.2 to 45.7% | 5.8 to 6.3% | 0 of 3 | 0.619 | 0.935 | 0.279 | 0.634 |
| arXiv 5k, Draft | 5% | 67 to 77 | 47.3 to 49.8% | 2.6 to 4.5% | 0 of 3 | 0.600 | 0.883 | 0.266 | 0.641 |

At 5,000 rows every seed keeps one cluster of 12.4% of the rows (seed agreement on clustered rows 0.98). A 5%
or 10% cap breaks it up: 6 to 10 more points of noise and less agreement between seeds (0.935, 0.883), for a
small NMI gain. At 20,000 rows 5% again removes a cluster that only one seed keeps (6.7%).

### The default: 50% (`TopicMapParams::max_cluster_share`, every preset)

Judged by ruling R22 (agreement with human labels, stability across seeds, no giant cluster, before time):

- every candidate share ends the collapse; epsilon does not, and is a distance that does not transfer;
- 20% changed no run of DBpedia, the parenting set or the arXiv samples, and changed arXiv 200k only where it
  had collapsed; the largest cluster in any healthy run was 12.4% (5k) and 7% (200k), so any cap from 20% to 50%
  leaves those runs as they are;
- **20% was the first choice, and failed on small inputs with few topics.** The README example (three equal groups
  of 30 rows) gave no cluster at all at 20%: each group is a third of the rows and has nothing inside it to split
  into. The `topic_map` doc example (3 groups became 6) and the int8 `topic_map` test (13 clusters against 9) broke
  too: groups above a fifth of the rows were cut into pieces. A cap
  should only stop one cluster from taking most of the rows, so the default is half: it ends the arXiv collapse
  (the collapsed cluster held 99.9%), and a topic map whose real structure is one subject above half the rows is
  the case the guard exists for;
- 5% would be better on arXiv 200k (no seed-dependent 7% cluster, seed agreement 0.93 to 0.96 on clustered
  rows) and neutral on DBpedia and the parenting set, but it broke up a cluster that is stable at 5,000 rows,
  where it added 10 points of noise and lost agreement between seeds; 10% did the same, less. A cap that adapts to
  n (5% from about 100,000 rows) would take both gains, but one corpus is not enough to fix it; it is left to the
  owner.

Commands: `public graph <data> <out> --layout5 --quality <q> --seed <s> [--space-epochs <e>]`, then
`public select <out>/layout5.f32 <out> off,s0.05,s0.1,s0.2,...` and `score.py labels`; end to end, `public map
... --max-share <share|off>`. Scripts and logs: `/work/clu-s21-*.sh` and `/work/clu-s21-logs` on the box.

## Code versions and what was not done

- The S19 section's runs used the descent at `8f86b18` (branch `clu-s19`; the earlier `43c2a78` gives the same
  lists with more memory) with the pool passed explicitly; the cell-search-only rows used the same search code.

- DBpedia full, seed 2, 512, 256 and the old-default run used the crate at `b4f73f0` (before the P1
  merge); the int8 run, the arXiv runs and the later kNN points used `2a258ba` (P1 merged: int8 and R12).
  The full seed-1 run was repeated at `2a258ba`: byte-identical labels (ARI 1.0), 349.7 s against 376.2 s
  (the spread between runs of the same code here is about 7%).
- The kNN recall of the Python side at 200k was not measured; only DBpedia has recall for both.
- Seeded umap-learn at 1M was not run (S14: unfinished after 94 minutes), so there is no Python end to end at
  1M, and the DBpedia layouts were not compared with umap-learn's.
- The noise rows were not placed on the map for the arXiv scores; only "clustered rows" and "noise as one
  class" are reported.
- One seed pair gives the seed floor (R9 used four).
