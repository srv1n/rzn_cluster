# Scale: input that does not fit, and the planner

What to do when the vectors, or the working memory for them, do not fit in RAM; and the rules `plan` applies. Section
numbers refer to `docs/SPEC-v1-fable.md` (2.12 survey, 2.13 placing, 2.14 planner); its section 12 (owner rulings)
overrides earlier text. The survey is amended here by rulings R2 (Matryoshka truncation is the reduction; PCA is not
in v1), R4 (sampling only above a threshold, reduce first, sample last), R9 (int8 is in v1; the fallback order is full,
then int8, then Matryoshka 512, then sampling; `min_dim` 512) and R14 (int8 scales are fixed at fit time and stored in
the model).
Measured speeds and memory are in `docs/PERFORMANCE.md`; the eval results are at the end of this file.

## 1. The survey of techniques

Sizes are computed for 5M rows; quality figures are published, and say so where they are for retrieval, not for
clustering.

| Technique | Published effect on quality | Memory at 5M (computed) | Time | Decision |
|---|---|---|---|---|
| **Matryoshka truncation** (keep the first m values, re-normalise) | EmbeddingGemma model card, MTEB Multilingual v2 mean: 768d 61.15, 512d 60.71, 256d 59.68, 128d 58.23. English v2: 69.67, 69.18, 68.37, 66.66. These are task scores, not map quality. On topic maps, E1 on EmbeddingGemma 2 (section 2): 512 at the edge of the seed floor, 256 and 128 outside it. | 768: 15.4 GB. 512: 10.2 GB. 256: 5.1 GB. 128: 2.6 GB. | Kernel work falls in proportion to m. One sequential copy pass. | **In v1, after int8** (rulings R2, R9), when the caller declares the model's supported sizes; not below `min_dim` 512. |
| **PCA** to 50 to 256 | Published as practice, without quality numbers for sentence embeddings: the `umap-learn` FAQ gives "high-dimensional embedding (300+) => PCA to reduce to 50 dimensions => UMAP" as a typical pipeline; scikit-learn's k-means guide says PCA first "can alleviate" inflated distances "and speed up the computations"; the openTSNE large-data example runs 1,306,127 rows on 50 principal components. | 64: 1.3 GB. 50: 1.0 GB. | Fit on a sample; project in one sequential pass: 4.9e11 operations for 768 to 64, about 1 to 2 s (derived). | **Dropped from v1** (ruling R2): v1 supports Matryoshka models only. On the void EmbeddingGemma 1 run truncation beat PCA at every size anyway. The layout's PCA *start* (`docs/ALGORITHMS.md`, part 6) is a different thing and stays. |
| **Scalar quantisation** (`int8`) | Hugging Face "Binary and Scalar Embedding Quantization": about 99.3% of retrieval score retained with rescoring; without rescoring it depends on the model (97% for mxbai-embed-large, 94.68% for e5-base-v2, 90.79% for all-MiniLM-L6-v2). Retrieval only. On topic maps, E1 on EmbeddingGemma 2: inside the seed floor (section 2). | 768: 3.8 GB (4 times smaller). | 3.0 to 4.8 times faster exact search in that article (an int8 kernel); here the kernel stays `f32`, so no speed-up (section 2). | **In v1, the first fallback** (rulings R9, R14). See section 2. |
| **Binary codes with re-ranking** | Same article: 92.53% retained without rescoring, 96.45% with; model-dependent (74.77% for e5-base-v2). | 768 bits: 0.48 GB (32 times smaller). | 15 to 46 times faster search in that article. | **Not in v1.** Needs a second kernel and a rescoring pass, and has the largest quality spread. |
| **`f16` storage** | None found. | 7.7 GB. | No stable `f16` kernel. | **No.** Halving is not enough at 5M by 1,024 (10.2 GB), and the engine holds `f32`. |
| **Product quantisation** | None found for clustering or layout. | Tens of bytes per row. | Needs codebook training and asymmetric distance code. | **No.** A search-index technique; the engine may use it for its own neighbours and hand them over with `KnnGraph::from_parts`. |
| **Memory-mapped input** | No effect on quality. | Input is not resident. | Fine for a sequential pass; the cell join reads rows in scattered order and would page. | **Yes, for the reduction pass only** (`Machine::input_in_ram = false`). After it, every step works on the reduced copy in RAM. |
| **Chunked kNN** | cuML partitions into clusters for data larger than device memory, "at the cost of accuracy". | Scratch per thread only. | See `docs/PERFORMANCE.md`. | **Already the design** (`docs/ALGORITHMS.md`, part 4). |
| **Mini-batch k-means** | scikit-learn: "generally only slightly worse than the standard algorithm". | No saving here. | Fewer passes. | **No.** Partition training already runs on a sample. |
| **Fit on a sample, place the rest** | openTSNE's large-data example embeds 25,000 of 1,306,127 rows first and adds the rest from their neighbours in the sample; note that it then optimises all rows again, so it is a start, not the final map. `hdbscan`'s prediction guide advises to "retrain your model periodically to avoid drift". No published loss figures for topic maps. | Fit memory is bounded by the sample. | Fit cost is bounded by the sample; placing is one kNN query per row. | **Last resort** (ruling R4), after reduction. |

**How the reduction works.** `Reduction::None`, `Int8` or `Truncate(m)`. For truncation every row is copied in
blocks, cut to its first m values, and re-normalised under cosine, giving an owned n by m `f32` working copy. For int8
see section 2. All later steps use the working copy. The reduction is stored in the model, so new rows go through the
same truncation or quantisation in `place`; no reduced copy of the fitted rows needs storing, because truncation is a
prefix of the stored vectors (ruling R8) and int8 codes are rebuilt from the stored vectors and the model's scales
(`quantise(&fitted_raw, model.int8_scales().unwrap(), ..)`).

**Why reduce before sampling (ruling R4).** A sample drops rows, and with them the small topics: a topic of 50 rows in
5M has about 5 rows in a 10% sample, below any useful `min_cluster_size`, so it becomes noise in the fit and its other
45 rows are then placed as noise. Reduction keeps every row. Below the sampling threshold (`fit_cap`) every row is
used, even when nothing fits; the plan says so in its notes.

**What E1 settled.** Whether maps and clusters built from cheaper vector forms match those built from full vectors on
the owner's data: int8 and `f16` yes, Matryoshka 512 at the edge, 256 and 128 no (section 2). The published numbers
above are retrieval and task scores; E1 is the measurement that sets the planner's order.

**Worked case (computed).** 5M by 768 on the 16 GB server, input memory-mapped: an int8 working copy is 3.8 GB,
working memory about 3.0 GB (600 bytes per row, measured in S14), scratch about 0.3 GB at 8 cores; 7.1 GB in total. A
512-value `f32` copy would be 10.2 GB, 13.5 GB in total. (With `fit_cap` at 1,000,000 the plan still fits on a
sample of 1M rows; E3 found no sample share inside the seed floor at 163k rows, section 4.)

## 2. The int8 working copy (P1; in v1 by ruling R9)

**Evidence.** Eval E1 on EmbeddingGemma 2 (backend repo,
`docs/system/knowledge-packs/topic-map-reduction-e1-gemma2-20261210.md`, commit e011a4d2e): 162,651 parenting
question titles, 768-value L2-normalised vectors, the Python reference pipeline (pynndescent kNN k = 15 cosine, UMAP
5-D and 2-D, fast_hdbscan with `min_cluster_size` 50 and `min_samples` 10), each variant scored against the seed-7
full-vector run. The floor is the full vectors at seeds 1 to 4. Aggregates only:

| Run | kNN recall@15 | ARI, all points | ARI, clustered points | Trustworthiness@15 | Noise share | Verdict |
|---|---|---|---|---|---|---|
| Full vectors, seeds 1 to 4 (floor) | 0.909 | 0.583 to 0.593 | 0.933 to 0.951 | 0.894 to 0.899 | 0.337 to 0.358 | |
| int8 (per dimension) | 0.906 | 0.587 | 0.947 | 0.894 | 0.351 | inside |
| `f16` | 0.909 | 0.580 | 0.961 | 0.894 | 0.344 | inside |
| Matryoshka 512 | 0.866 | 0.556 | 0.949 | 0.895 | 0.339 | at the edge |
| Matryoshka 256 | 0.796 | 0.475 | 0.885 | 0.897 | 0.346 | outside |
| Matryoshka 128 | 0.668 | 0.361 | 0.868 | 0.891 | 0.362 | outside |

Limits stated by the evidence: one corpus of short titles. An earlier run on EmbeddingGemma 1 is void (wrong model).
From this the owner ruled (R9): fallback order full, int8, Matryoshka 512, sampling; `min_dim` 512.

**What it is** (`Reduction::Int8`, `reduce.rs`). Per-dimension symmetric scales: `scale_j = max |x_j| / 127` over the
kept rows, a value stored as `round(x_j / scale_j)` clamped to -127..=127. Under cosine each row is unit-normalised
first (as E1's vectors were). The worst round-trip error is half a scale step (tested: `tests/int8.rs`). Excluded rows
are stored as code -128, which reads back as NaN, so the guards exclude them again and row ids never change. Rows that
become identical after quantisation collapse as duplicates, as rows do after truncation.

**Scales are part of the model** (ruling R14). They are fixed when the fit's copy is made (on the sample, when the plan
samples) and stored in `ModelParts::int8_scales` (model format version 2; version 1 models, which have no scales, still
load). `place` quantises new rows with the stored scales, so a placement stays a pure function of (model, row, seed);
a value beyond 127 times its scale is clamped. `quantise(v, scales, c)` rebuilds the fitted int8 vectors from the raw
fitted rows with the stored scales, byte for byte.

**One kernel.** Every step reads rows by gathering blocks into `f32` scratch; for an int8 copy the gather de-quantises
the block into that same scratch, and the block goes through the same `matrixmultiply` call. No second kernel and no
new dependency. The cost is one multiply per value gathered, which is small next to the kernel's `2 x p` operations
per value of a block multiplied against p rows; making the copy reads the input twice (once for the scales). Neither
has been timed yet (S14 timed the `f32` path only).

**Memory per row** (computed, d = 768, `bytes_per_row` 600, measured in S14):

| Form | Working copy per row | Plus working memory | Per row, total | 1M rows | 5M rows |
|---|---|---|---|---|---|
| `f32`, input memory-mapped | 3,072 B (4 d) | 600 B | 3,672 B | 3.7 GB | 18.4 GB |
| `f32`, input in RAM | 0 (the input is used as it is) | 600 B | 600 B | 0.6 GB | 3.0 GB |
| int8 | 768 B (d), plus 4 d bytes of scales once | 600 B | 1,368 B | 1.4 GB | 6.8 GB |
| Matryoshka 512, `f32` | 2,048 B | 600 B | 2,648 B | 2.6 GB | 13.2 GB |

Scratch is the same for both forms (`f32` blocks), about 32 MB per core at d = 768. An int8 copy saves memory only
against a copy: when the input is already resident, the full dimension needs no copy and the planner keeps it.

**Agreement with `f32` in the crate** (`tests/int8.rs`, synthetic topics, 3,000 by 64): kNN recall@15 of the int8 graph
against the `f32` graph 0.985 under cosine and 0.982 under Euclidean, exact and partitioned; `topic_map` on 1,200 by 32
gives the same clusters as `f32` (ARI 1.0).

## 3. The planner's rules, as implemented (`src/plan.rs`)

`plan(n, d, &machine, &budget, &hints)` is a pure function: no clock, no probe, so the same inputs give the same plan,
notes included. `Machine::detect(ram_cap)` measures total RAM and cores (ruling R3): `/proc/meminfo` lowered to the
cgroup limit on Linux, `sysctl -n hw.memsize` on macOS, PowerShell's `Win32_ComputerSystem.TotalPhysicalMemory` on
Windows (untested), none elsewhere (then a cap is required); a caller's cap wins when lower. `calibrate()` times the
kernel for about 0.2 s and is the only part that touches the machine; `topic_map` runs it only when a time budget is
set and the machine has no kernel rate. Rule 5 of the spec (PCA ladder) does not exist in v1.

| Rule | What it decides | Implemented as | Default threshold |
|---|---|---|---|
| 1 | kNN method | Supplied neighbours: no kNN step (and no reduction or sampling: the graph fixes the rows). Else fitted rows at most `exact_below`: exact, else partitioned with `probes`. | 30,000 (measured, S3) and 16 (E2, section 4) |
| 2 | Memory | Peak = working copy + `bytes_per_row` x fitted rows + cores x (gathered 1,024-row block + 4,096-row cell + one 1,024 x 4,096 output block) x 4 bytes, plus one placement chunk (32,768 rows) when sampling. Working copy: the sample (fit x m x w) when sampling; else n x m x w when reducing (int8 or truncation) or when the input is not in RAM; else 0; w is 4 bytes for `f32`, 1 for int8. Above `exact_below` fitted rows the per-row figure is the larger of `bytes_per_row` and the kNN step's: `pool_bytes` times its pool (`bits_pool` with 1-bit codes), plus its codes (S20: the padded width / 8 + 4 bytes for 1-bit codes from `bits_min_dim` values, the padded width + 8 for int8 from 256). `Thorough`'s int8 codes may exceed spec 5.3 (ruling R17; the note says so); when its plan does not fit, the kNN step takes `Standard`'s settings, with a note. Must be at most RAM less `reserve_bytes`. | 600 bytes per row (measured, S14); 21 bytes per pool entry (S19); 2 GB reserve (a policy choice) |
| 3 | Full dimension | Used when rule 2 and the time budget hold. The gold-standard configuration. | |
| 4 | Reduction | Else the first that satisfies both, in the order of ruling R9: the int8 working copy at full dimension (`PlanLimits::int8`, on by default), then the largest size in `Hints::matryoshka_dims` not below `min_dim`. The note compares the full dimension's need with the limit, and says what int8 needed when truncation was chosen. int8 costs the full dimension's kernel work plus a second read of the input, so a time budget the full dimension misses goes to truncation. | `min_dim` 512 (E1, ruling R9) |
| 6 | Sampling | Above `fit_cap` rows: fit on `fit_cap` rows with the first candidate that fits; if none fits, the candidate that allows the largest sample (binary search each, at least k + 1); place the rest. At or below `fit_cap` every row is fitted; when nothing fits, with the fastest candidate within memory, else the one with the smallest peak (int8 when it is on). | `fit_cap` 1,000,000, the owner's threshold (R4); E3 found no sample share inside the seed floor (section 4) |
| 7 | HDBSCAN path | Fitted rows at most `hdbscan_exact_below`: exact, else the graph path. | 5,000 (measured, S14; S6 and S7 had 30,000) |
| 8 | Time | Seconds from operation counts: kNN kernel work at `kernel_efficiency` of the calibrated rate (exact `2 f^2 m`; partitioned: training, assignment, join over `probes + 1` cells) plus the refinement pass at `refine_value_core_seconds` per row and value, two layouts' fuzzy graph and start at `layout_value_core_seconds` per row and value and their epochs at `epoch_core_seconds` per node and epoch, HDBSCAN at `pair_core_seconds` per pair (exact) or `graph_row_core_seconds` per row, one pass over the input at `copy_bytes_per_second` (two for int8; de-quantisation is not modelled), placing the rest. With codes (S20) the join and the descent are counted per compared pair and word (1-bit) or value (int8), plus encoding and the re-rank; the layouts run `large_epochs` epochs above 10,000 rows (80 in `Draft`) and one layout fewer with `skip_map`. `None` without a kernel rate; a budget without a rate is ignored with a note. | 0.7, 2.5e-7, 5e-8, 3.5e-6, 4e-8, 2e-4 and 3e9 (measured, S14, M1 Pro) |

Each rule that fires adds a `PlanNote { rule, value, limit, text }` with the two numbers it compared; rule 6's note
says when `fit_cap` is at its default and what E3 found. For example, from `cargo run --example plan -- 5000000 768 16 600`:

```text
rule 4: full dimension needs 1831 s, budget 600 s; int8 needs 1.8 GB, 1836 s; truncated to 512, min_dim 512
rule 6: 5000000 rows, above fit_cap 1000000 (default; in eval E3 every sampled fit fell outside the seed floor); at 512 values only 208073 rows fit: fit on them, place the rest
```

and on 1M by 768 from a memory-mapped file, 8 cores, with RAM one byte short of the full dimension's 3.9 GB peak plus
the 2 GB reserve (`tests/int8.rs`, `planner_picks_int8_at_the_right_budgets`):

```text
rule 4: full dimension needs 3.9 GB, 3.9 GB available; int8 working copy at 768 values (ruling R9), 1.6 GB
```

With the input in RAM, truncation costs memory (a copy where the full dimension needs none), so only time can make it
worth it; with a memory-mapped input it shrinks the copy. A sampled fit at full dimension needs no copy of all rows
(the rest are placed chunk by chunk, read in row order), so above `fit_cap` the plan usually keeps full precision.

**Default per scale band**, as the rules produce it:

| Band | Plan |
|---|---|
| Fitted rows up to `exact_below` | Full precision, exact kNN; exact HDBSCAN up to `hdbscan_exact_below` (5,000), the graph path above. |
| Larger, and input plus working memory fit | Full precision, partitioned kNN, graph HDBSCAN. The gold standard. |
| Does not fit at full dimension | The int8 working copy at full dimension (rulings R9, R14), then as above. |
| int8 does not fit either, or over the time budget | Matryoshka truncation to the largest size that does, not below 512, then as above. |
| Still does not fit, or n above `fit_cap` | Fit on a sample (at the reduced size if needed), place the rest. |

**Placing the rest.** The sampled build draws a seeded sample of the non-excluded rows (a partial Fisher-Yates), fits
it, then places every other row with `place` in chunks of 32,768 rows in row order. A placement depends on its row
alone, so chunking changes nothing. The report says which rows were `Fitted`, `Placed` or `Excluded`; representatives
come from fitted rows. When the map is later stale, see `docs/TOPIC_MAPS.md`.

## 4. Eval results (story S15, spec 6.4)

E2 to E5 were run on 10 and 11 Dec 2026 on the owner's 163k set (ruling R13). E1 is the owner's own run (section 2,
ruling R9) and is reused, not repeated. There is no 1M owner dataset; every number below is for one corpus of
162,651 rows, and no threshold is checked at 1M.

**Data.** 162,651 Reddit parenting question titles, EmbeddingGemma 2 (`Clustering` prompt), 768 values, L2-normalised,
cosine. 160,837 distinct rows after the guards collapse 1,814 exact duplicates. Only aggregate numbers appear here.

**Settings.** HDBSCAN `min_cluster_size` 50 and `min_samples` 10, set explicitly in every run (ruling R12's values
at this n), k = 15. Everything else is at the crate's defaults on branch `clu-s15`. E2 to E4 ran on the code before
the probes change below (8 probes). E5's 1% steps ran after it (16 probes). M1 Pro, 3 Rayon threads at `nice 19`,
1-minute load 4 to 24. Times are wall seconds under that load: compare them with each other, not with
`docs/PERFORMANCE.md`.

**Gold standard and seed floor.** Gold is the full pipeline on an exact kNN graph of the raw 768-d rows. The graph
holds the exact cosine top 15 among the distinct rows, computed once in NumPy; the crate's partitioned graph at 8
probes has recall 0.980 against it, as in S3 against the crate's own exact graph (0.979). Gold ran at seeds 1 to 5.
The reference is seed 1. The seed floor is seeds 2 to 5 scored against it: no variant has to agree with gold more
closely than gold agrees with itself. Gold's graph does not depend on the seed, so this floor holds only the layout's
and HDBSCAN's randomness. It is the strict floor the spec asks for.

**Measures** (`benches/evals.py score`), each against the reference run:
- ARI on all rows, noise as one class.
- ARI on the rows clustered in both runs.
- Noise share.
- Cluster count.
- Small-topic recall: the share of the reference's 378 clusters under 4 x 50 = 200 rows that some cluster matches with
  Jaccard at least 0.5.
- Trustworthiness at 15 of the 2-D map on a fixed 5,000-row sample (scikit-learn, cosine).

**Pass rule** (spec 6.4): ARI, small-topic recall and noise share inside the floor's range, and trustworthiness within
0.02 of gold. A variant with several seeds is judged on its mean, and its range is shown beside it.

Commands: `cargo bench --bench evals -- gold|run|stale ...` (modes in the header of `benches/evals.rs`), then
`python3 -I benches/evals.py score|stale ...`.

### Seed floor (gold, exact kNN)

| Run | ARI all | ARI clustered | Noise | Clusters | Small-topic recall | Trust@15 |
|---|---|---|---|---|---|---|
| seed 1 (reference) | 1 | 1 | 0.285 | 498 | 1 | 0.877 |
| seed 2 | 0.692 | 0.963 | 0.284 | 519 | 0.913 | 0.878 |
| seed 3 | 0.684 | 0.967 | 0.298 | 522 | 0.910 | 0.879 |
| seed 4 | 0.676 | 0.955 | 0.303 | 519 | 0.913 | 0.881 |
| seed 5 | 0.662 | 0.950 | 0.285 | 510 | 0.889 | 0.878 |
| **Floor (seeds 2 to 5)** | **0.662 to 0.692** | **0.950 to 0.967** | **0.284 to 0.303** | 510 to 522 | **0.889 to 0.913** | 0.877 to 0.881 |

A gold run took 28 to 30 s at 3 threads. The 2-D maps' trustworthiness sits about 0.02 below E1's figures (0.894 to
0.899), which came from the Python pipeline (umap-learn). Every variant below is within 0.02 of gold on
trustworthiness, so that measure never decides a result here.

### E1: reduction (reused; owner's run, ruling R9)

Scored against the full vectors across seeds (section 2, and the evidence in the backend repository):
- int8: inside the seed floor (kNN recall 0.906, ARI 0.587 on all rows and 0.947 on clustered rows).
- f16: inside.
- Matryoshka 512: at the floor's edge (0.866 / 0.556 / 0.949).
- 256 and 128: outside.

The owner ruled the fallback order full, int8, Matryoshka 512, sampling, with **`min_dim` 512**. It is in the code
(`PlanLimits::min_dim`, merged from story P1). E1 used pynndescent, so its floor also holds kNN randomness, and its
ARIs are not comparable with the exact-graph floor above.

### E2: approximate kNN (`probes`, cell count)

Recall at 15 of the partitioned graph against gold, over all 160,837 nodes, one refinement pass, graph seeded 7.
kNN seconds at 3 threads are in brackets.

| Cells | 2 probes | 4 | 8 | 12 | 16 |
|---|---|---|---|---|---|
| √n (401) | 0.919 (11.9) | 0.957 (13.2) | 0.980 (17.9) | 0.988 (20.1) | 0.991 (24.0) |
| 2 √n | 0.902 (13.9) | 0.944 (15.5) | 0.971 (17.9) | 0.981 (19.9) | 0.986 (22.0) |
| 4 √n | 0.883 (24.2) | 0.930 (28.7) | 0.961 (28.7) | 0.974 (31.4) | 0.980 (31.6) |

Without refinement, √n cells: 2 probes 0.804 (4.9 s), 8 probes 0.932 (9.9 s). More cells never helped: at equal
probes they lose recall and take longer. The cell factor stays 1.

Downstream, each graph setting is built once (graph seed fixed), and the pipeline runs on it at seeds 2 to 5 against
the reference. This separates the graph's error from the graph's own randomness. Mean, with the range in brackets:

| Setting (√n cells) | Recall | ARI all | ARI clustered | Noise | Small-topic recall | Trust@15 | Verdict |
|---|---|---|---|---|---|---|---|
| Floor | 1 | 0.678 (0.662 to 0.692) | 0.959 | 0.293 | 0.906 (0.889 to 0.913) | 0.879 | |
| 4 probes, refine 1 | 0.958 | 0.494 (0.477 to 0.515) | 0.872 | 0.284 | 0.791 (0.778 to 0.807) | 0.888 | outside |
| **8 probes, refine 1 (old default)** | 0.980 | **0.612 (0.587 to 0.637)** | 0.949 | 0.292 | **0.860 (0.849 to 0.876)** | 0.883 | **outside** |
| 12 probes, refine 1 | 0.988 | 0.629 (0.614 to 0.657) | 0.950 | 0.299 | 0.878 (0.852 to 0.899) | 0.882 | outside |
| 8 probes, refine 2 | 0.986 | 0.646 (0.607 to 0.672) | 0.958 | 0.290 | 0.884 (0.862 to 0.907) | 0.881 | outside (edge) |
| **16 probes, refine 1 (new default)** | 0.991 | **0.671 (0.652 to 0.687)** | 0.962 | 0.285 | **0.880 (0.857 to 0.913)** | 0.879 | ARI and noise inside; small-topic recall 0.009 under |
| 16 probes, refine 2 | 0.993 | 0.662 (0.632 to 0.687) | 0.957 | 0.294 | 0.895 (0.865 to 0.923) | 0.880 | inside (edge) |
| 24 probes, refine 1 | 0.995 | 0.663 (0.623 to 0.696) | 0.958 | 0.289 | 0.897 (0.878 to 0.915) | 0.879 | inside (edge) |
| 8 probes, graph seed varying (shipped behaviour before) | 0.979 to 0.980 | 0.607 (0.582 to 0.641) | 0.944 | 0.293 | 0.860 (0.825 to 0.881) | 0.883 | outside |

- At the old default (8 probes, recall 0.980), all four seeds fall below the floor on ARI and on small-topic recall.
  Paired with the gold run at the same pipeline seed, its ARI against the reference is 0.04 to 0.11 lower.
- Agreement climbs with recall and reaches the floor at about 0.99. Above that, the 16, 16 plus refine and 24
  settings differ by less than their own seed-to-seed spread (±0.03).
- The old default's ARI of about 0.6 also explains E1's lower floor (0.58 to 0.59): pynndescent's graph varies with
  the seed.

**Set: `probes` 16** (`KnnParams::probes` and `PlanLimits::probes`, from 8). It is the cheapest setting whose mean
ARI is inside the floor: kNN 24.0 s against 17.9 s here, about a third more. Its small-topic recall mean, 0.880, is
0.009 below the floor's lowest value, so that bar is **not met at 16**. Settings at 0.993 to 0.995 recall reach 0.895
to 0.897 but cost more and are not distinguishable from 16 on ARI. Cell factor 1 and one refinement pass are
unchanged. `PlaceParams::probes` stays 8: no eval measured placement neighbours. A recall bar of 0.99, not 0.90, is
what keeps clusters inside the floor on this data.

### E3: fit on a sample, place the rest (`fit_cap`, `far_quantile`)

The planner fits on a seeded sample (`PlanLimits::fit_cap` = share x n) and places the other rows with `place`. Scores
are for the whole map (fitted and placed rows) against the reference. Seed 7. The sampled fit uses the plan's own kNN (8 probes above 30,000 fitted rows, exact below).
`min_cluster_size` stayed 50 for the first four rows. The last four scale it with the fitted rows (50 x share, at least
10), as ruling R12 would do on a fit of that size.

| Share (rows fitted) | `min_cluster_size` | Clusters | ARI all | ARI clustered | Noise | Small-topic recall | Trust@15 | `topic_map` s |
|---|---|---|---|---|---|---|---|---|
| Full fit (E2, 8 probes) | 50 | 485 | 0.557 | 0.927 | 0.277 | 0.820 | 0.882 | 67.9 |
| 50% (81,326) | 50 | 275 | 0.279 | 0.849 | 0.288 | 0.262 | 0.892 | 26.2 |
| 25% (40,663) | 50 | 149 | 0.188 | 0.766 | 0.274 | 0.024 | 0.893 | 16.4 |
| 10% (16,265) | 50 | 71 | 0.099 | 0.554 | 0.201 | 0 | 0.895 | 28.9 |
| 5% (8,133) | 50 | 31 | 0.101 | 0.217 | 0.138 | 0 | 0.906 | 20.9 |
| 50% | 25 | 494 | 0.303 | 0.835 | 0.272 | 0.537 | 0.892 | 30.7 |
| 25% | 12 | 489 | 0.208 | 0.728 | 0.278 | 0.386 | 0.893 | 18.7 |
| 10% | 10 | 254 | 0.182 | 0.721 | 0.283 | 0.130 | 0.895 | 27.2 |
| 5% | 10 | 143 | 0.120 | 0.649 | 0.287 | 0.008 | 0.906 | 22.5 |

- No share passes, not even 50% with `min_cluster_size` scaled to the sample. Its ARI on all rows is 0.303 against
  the floor's 0.662 to 0.692, and its small-topic recall 0.537 against 0.889 to 0.913.
- Purity at 50% (`min_cluster_size` 25): the share of clustered rows whose cluster's majority reference cluster is
  their own. It is 0.87 for rows known to be placed and 0.91 for the others, against 0.97 between two gold seeds.
  Both the sampled fit and the placement lose agreement.
- Noise is assigned to different rows by the vote than by HDBSCAN, which is most of the drop on all rows.
- At 10% and 5% the sampled fit is under 30,000 rows and has no cells, so placement searches every fitted row; that is
  why those placements are slower than at 25%.

*Placement labels (spec 6.2).* This is the ARI of the sampled map against a full refit. It is recorded in the table
above (0.10 to 0.30) and is far below the floor at every share. No sampled configuration meets the bar, so there is no
placement-label bar to set from a passing variant.

`far_quantile` (the noise rule for placed rows), placed rows re-placed on the same fit. Each cell is ARI on all rows,
then noise share:

| Share, `min_cluster_size` | 0.5 | 0.75 | 0.9 | 0.95 | 0.99 | 1 (default) |
|---|---|---|---|---|---|---|
| 50%, 25 | 0.203 / 0.466 | 0.261 / 0.370 | 0.291 / 0.311 | 0.298 / 0.291 | 0.302 / 0.275 | **0.303 / 0.272** |
| 25%, 12 | 0.126 / 0.567 | 0.179 / 0.425 | 0.204 / 0.335 | 0.209 / 0.304 | 0.208 / 0.281 | 0.208 / 0.278 |
| 10%, 10 | 0.105 / 0.622 | 0.154 / 0.449 | 0.176 / 0.348 | 0.182 / 0.313 | 0.182 / 0.285 | 0.182 / 0.283 |
| 5%, 10 | 0.081 / 0.647 | 0.113 / 0.461 | 0.122 / 0.356 | 0.122 / 0.319 | 0.120 / 0.290 | 0.120 / 0.287 |

Over all eight E3 fits, no quantile below 1 beat 1 by more than 0.002 ARI. Quantiles at or below 0.9 lowered ARI and
pushed the noise share above the reference's 0.285.

**Set:** `far_quantile` **stays 1**, now measured rather than provisional. `fit_cap` **stays 1,000,000**, the owner's
threshold (ruling R4). The smallest acceptable share at 163k is 100%: no sample passes. So sampling is only a last
resort for memory or time, and E3 gives no value to move `fit_cap` to. Lowering it would bring sampling in where the
data fits, and that is what fails. Whether a 1M fit is acceptable for 5M rows is not measured, since no owner set that
large exists. The planner's rule 6 note now says so (section 3), instead of "provisional until E3".

### E4: near duplicates (`dup_eps`)

The exact graph's nearest-neighbour distances show how many near duplicates the data holds (1 - cosine, distinct
rows). The share of rows within each distance of their nearest neighbour:

| Within | 0.0005 | 0.001 | 0.002 | 0.005 | 0.01 | 0.02 | 0.05 |
|---|---|---|---|---|---|---|---|
| Share of rows | 0.034 | 0.037 | 0.043 | 0.076 | 0.158 | 0.393 | 0.897 |

`dup_eps` swept on the real rows (8 probes, seed 7; the baseline is the E2 run at 8 probes, seed 7):

| `dup_eps` | Rows collapsed | Clusters | ARI all | ARI clustered | Noise | Small-topic recall |
|---|---|---|---|---|---|---|
| 0 (default) | 0 | 485 | 0.557 | 0.927 | 0.277 | 0.820 |
| 0.001 | 3,616 | 483 | 0.541 | 0.928 | 0.309 | 0.762 |
| 0.002 | 4,325 | 475 | 0.587 | 0.952 | 0.289 | 0.780 |
| 0.005 | 7,568 | 460 | 0.539 | 0.929 | 0.301 | 0.709 |
| 0.01 | 15,814 | 439 | 0.462 | 0.907 | 0.317 | 0.638 |
| 0.02 | 41,368 | 408 | 0.313 | 0.795 | 0.356 | 0.466 |

Planted copies were appended to the real rows: 5% or 20% of n extra rows, in groups of 20 copies of one random row.
Exact copies were byte-equal; near copies were at cosine distance about 0.002 or 0.01 from their source. Scores cover
the original rows. "Planted noise" is the noise share of the copies:

| Planted | `dup_eps` 0 | 0.005 | 0.01 | 0.02 |
|---|---|---|---|---|
| 5% exact | ARI 0.638, small 0.897, planted noise 0.24 | | | |
| 5% near (0.002) | 0.616, 0.852, 0.65 | 0.481, 0.730, 0.29 | 0.433, 0.661, 0.35 | 0.319, 0.471, 0.33 |
| 5% near (0.01) | 0.582, 0.828, 0.68 | 0.510, 0.706, 0.67 | 0.419, 0.624, 0.62 | 0.271, 0.471, 0.35 |
| 20% exact | 0.556, 0.878, 0.24 | | | |
| 20% near (0.002) | 0.508, 0.807, 0.54 | 0.480, 0.802, 0.30 | 0.424, 0.683, 0.32 | 0.317, 0.484, 0.35 |
| 20% near (0.01) | 0.553, 0.812, 0.52 | 0.481, 0.698, 0.51 | 0.457, 0.675, 0.31 | 0.292, 0.521, 0.34 |

- On the real rows, every `dup_eps` above 0 lowered small-topic recall: by 0.04 to 0.35, against a floor spread of
  0.024. It also cost clusters (485 down to 408). Collapsing near-identical titles removes the small topics made of
  them, although their weight is kept.
- Planted near copies do show the clique problem of spec 2.11. At `dup_eps` 0, groups of 20 near copies and their
  source fall into noise (planted noise 0.52 to 0.68, against 0.24 for exact copies). The original rows, though, stay
  where they were without copies (ARI 0.51 to 0.62 against the baseline's 0.557).
- A `dup_eps` that rescues the copies (0.005 for 0.002-copies) damages the real rows more than the copies did.
- Exact copies are already collapsed by the guards and cost nothing at 5%.

**Set:** `dup_eps` **stays 0** (exact duplicates only), now measured. No value tried is safe on real data. An engine
that knows of reposts should collapse them itself (or pass them as exact copies) rather than rely on a distance.

### E5: staleness (placed share, noise gap, distance ratio)

Questions are put in post-time order: Reddit's base-36 post ids. Each of the 160,700 rows that has a `created_utc` in
the crawl's post dumps agrees with that order, except for one adjacent pair. The map is fitted on the oldest half
(81,325 rows, seed 7). The newer rows are placed in time order. At each step the map (fitted plus placed labels) is
compared with full rebuilds of the same rows at seeds 1 to 3. The floor at each step is the three rebuilds against each
other. Ranges are over the three rebuilds.

Steps of 1% of all rows (1,627 rows), 16 probes:

| Step | Placed share | Noise gap | Distance ratio | ARI all against rebuild | Floor | ARI clustered | Floor |
|---|---|---|---|---|---|---|---|
| 0 | 0 | 0 | 0 | 0.608 to 0.671 | 0.601 to 0.634 | 0.939 to 0.970 | 0.933 to 0.964 |
| 1 | **0.020** | -0.063 | 1.035 | **0.586 to 0.605** | **0.579 to 0.642** | 0.930 to 0.931 | 0.900 to 0.955 |
| 2 | 0.039 | -0.053 | 1.022 | 0.541 to 0.571 | 0.582 to 0.669 | 0.873 to 0.938 | 0.862 to 0.969 |
| 3 | 0.057 | -0.054 | 1.015 | 0.543 to 0.584 | 0.591 to 0.640 | 0.907 to 0.944 | 0.881 to 0.936 |
| 4 | 0.074 | -0.051 | 1.007 | 0.478 to 0.490 | 0.574 to 0.607 | 0.835 to 0.885 | 0.850 to 0.905 |
| 5 | 0.091 | -0.048 | 1.005 | 0.513 to 0.525 | 0.637 to 0.654 | 0.925 to 0.934 | 0.973 to 0.982 |
| 7 | 0.123 | -0.044 | 1.015 | 0.456 to 0.484 | 0.617 to 0.646 | 0.892 to 0.912 | 0.946 to 0.948 |
| 10 | 0.167 | -0.043 | 1.018 | 0.451 to 0.468 | 0.662 to 0.687 | 0.877 to 0.896 | 0.960 to 0.974 |

Steps 6, 8 and 9 are left out of the table; all three were outside the floor.

Steps of 5% of all rows, 8 probes (the first run): the map left the floor at the first step (placed share 0.091:
ARI 0.497 to 0.528, floor 0.582 to 0.625). It fell steadily to 0.246 to 0.285 at placed share 0.5 (floor 0.570 to
0.614). The noise gap stayed between -0.054 and -0.044, and the distance ratio between 1.00 and 1.03.

- The map stops agreeing with a rebuild very early. Placed rows can only join clusters that existed at fit time,
  while a rebuild over more rows finds new ones (282 clusters at the fit, 349 to 365 at 60% of the rows, at a fixed
  `min_cluster_size` of 50).
- The two drift measures did not see it on this data. The noise gap was negative from the first step: the neighbour
  vote calls fewer rows noise than HDBSCAN did. The distance ratio was flat. New questions in this corpus land among
  old ones; what changes is how they group.

**Set: `StalenessThresholds::default()` now has `max_placed_share` 0.02** (the last step inside the floor; 3.9% was
outside, and so was every larger share). `max_noise_gap` and `max_distance_ratio` stay unset: E5 gives no value for
them, because neither moved while agreement fell. Before this change no threshold had a default. A caller who
accepts drift beyond the floor (one rebuild per 2% growth is frequent for a daily index; a rebuild of 163k rows takes
about a minute) sets a larger share explicitly. The ARI on clustered rows stayed inside its floor up to 5.7%. A caller
who cares only how the clustered rows group, not which rows are noise, has some room there.

### Thresholds set by S15

| Threshold | Before | After | Source |
|---|---|---|---|
| `min_dim` | 256 (provisional) | 512 | E1, ruling R9 (merged from P1) |
| `probes` (`KnnParams`, `PlanLimits`) | 8 | **16** | E2: 8 outside the floor, 16 at it |
| Cell factor, refinement | 1, 1 | unchanged | E2: more cells never helped |
| `fit_cap` | 1,000,000 (provisional) | 1,000,000 (owner's threshold) | E3: no share passes, so no value to move to |
| `far_quantile` | 1 (provisional) | 1 | E3: lower quantiles no better |
| `dup_eps` | 0 (provisional) | 0 | E4: every value above 0 hurt real rows |
| `max_placed_share` | none | **0.02** | E5 |
| `max_noise_gap`, `max_distance_ratio` | none | none | E5: neither tracked the loss |

**Bars not met.**
- E2 at 16 probes: small-topic recall 0.880 against the floor's 0.889.
- E3: every sampled share (ARI 0.10 to 0.30 against 0.662 to 0.692).
- E5: any placed share above 2%.

E1's Matryoshka 512 is at the floor's edge (section 2).
