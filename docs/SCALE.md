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
512-value `f32` copy would be 10.2 GB, 13.5 GB in total. (With the provisional `fit_cap` of 1,000,000 the plan still
fits on a sample of 1M rows; E3 sets `fit_cap`.)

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
| 1 | kNN method | Supplied neighbours: no kNN step (and no reduction or sampling: the graph fixes the rows). Else fitted rows at most `exact_below`: exact, else partitioned with `probes`. | 30,000 and 8 (measured, S3) |
| 2 | Memory | Peak = working copy + `bytes_per_row` x fitted rows + cores x (gathered 1,024-row block + 4,096-row cell + one 1,024 x 4,096 output block) x 4 bytes, plus one placement chunk (32,768 rows) when sampling. Working copy: the sample (fit x m x w) when sampling; else n x m x w when reducing (int8 or truncation) or when the input is not in RAM; else 0; w is 4 bytes for `f32`, 1 for int8. Must be at most RAM less `reserve_bytes`. | 600 bytes per row (measured, S14); 2 GB reserve (a policy choice) |
| 3 | Full dimension | Used when rule 2 and the time budget hold. The gold-standard configuration. | |
| 4 | Reduction | Else the first that satisfies both, in the order of ruling R9: the int8 working copy at full dimension (`PlanLimits::int8`, on by default), then the largest size in `Hints::matryoshka_dims` not below `min_dim`. The note compares the full dimension's need with the limit, and says what int8 needed when truncation was chosen. int8 costs the full dimension's kernel work plus a second read of the input, so a time budget the full dimension misses goes to truncation. | `min_dim` 512 (E1, ruling R9) |
| 6 | Sampling | Above `fit_cap` rows: fit on `fit_cap` rows with the first candidate that fits; if none fits, the candidate that allows the largest sample (binary search each, at least k + 1); place the rest. At or below `fit_cap` every row is fitted; when nothing fits, with the fastest candidate within memory, else the one with the smallest peak (int8 when it is on). | `fit_cap` 1,000,000: **provisional** until E3 |
| 7 | HDBSCAN path | Fitted rows at most `hdbscan_exact_below`: exact, else the graph path. | 5,000 (measured, S14; S6 and S7 had 30,000) |
| 8 | Time | Seconds from operation counts: kNN kernel work at `kernel_efficiency` of the calibrated rate (exact `2 f^2 m`; partitioned: training, assignment, join over `probes + 1` cells) plus the refinement pass at `refine_value_core_seconds` per row and value, two layouts' fuzzy graph and start at `layout_value_core_seconds` per row and value and their epochs at `epoch_core_seconds` per node and epoch, HDBSCAN at `pair_core_seconds` per pair (exact) or `graph_row_core_seconds` per row, one pass over the input at `copy_bytes_per_second` (two for int8; de-quantisation is not modelled), placing the rest. `None` without a kernel rate; a budget without a rate is ignored with a note. | 0.7, 2.5e-7, 5e-8, 3.5e-6, 4e-8, 2e-4 and 3e9 (measured, S14, M1 Pro) |

Each rule that fires adds a `PlanNote { rule, value, limit, text }` with the two numbers it compared; a threshold at
its provisional default says so in the note. For example, from `cargo run --example plan -- 5000000 768 16 600`:

```text
rule 4: full dimension needs 1164 s, budget 600 s; int8 needs 1.8 GB, 1169 s; truncated to 512, min_dim 512
rule 6: 5000000 rows, above fit_cap 1000000 (provisional until E3); at 512 values only 496021 rows fit: fit on them, place the rest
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

## 4. Eval results

*This section is filled by story S15 (evals E2 to E5). E1 is the owner's run on EmbeddingGemma 2, reused as ruling R9
says (section 2): it set `min_dim` to 512 and put int8 before truncation. Until S15, the thresholds marked
provisional above have no measured value.*
