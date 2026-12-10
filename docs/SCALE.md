# Scale: input that does not fit, and the planner

What to do when the vectors, or the working memory for them, do not fit in RAM; and the rules `plan` applies. Section
numbers refer to `docs/SPEC-v1-fable.md` (2.12 survey, 2.13 placing, 2.14 planner); its section 12 (owner rulings)
overrides earlier text. The survey is amended here by rulings R2 (Matryoshka truncation is the reduction; PCA is not
in v1), R4 (sampling only above a threshold, reduce first, sample last) and P1 (a pending int8 working copy).
Measured speeds and memory are in `docs/PERFORMANCE.md`; the eval results are at the end of this file.

## 1. The survey of techniques

Sizes are computed for 5M rows; quality figures are published, and say so where they are for retrieval, not for
clustering.

| Technique | Published effect on quality | Memory at 5M (computed) | Time | Decision |
|---|---|---|---|---|
| **Matryoshka truncation** (keep the first m values, re-normalise) | EmbeddingGemma model card, MTEB Multilingual v2 mean: 768d 61.15, 512d 60.71, 256d 59.68, 128d 58.23. English v2: 69.67, 69.18, 68.37, 66.66. These are task scores, not map quality. | 768: 15.4 GB. 512: 10.2 GB. 256: 5.1 GB. 128: 2.6 GB. | Kernel work falls in proportion to m. One sequential copy pass. | **The reduction in v1** (ruling R2), when the caller declares the model's supported sizes. |
| **PCA** to 50 to 256 | Published as practice, without quality numbers for sentence embeddings: the `umap-learn` FAQ gives "high-dimensional embedding (300+) => PCA to reduce to 50 dimensions => UMAP" as a typical pipeline; scikit-learn's k-means guide says PCA first "can alleviate" inflated distances "and speed up the computations"; the openTSNE large-data example runs 1,306,127 rows on 50 principal components. | 64: 1.3 GB. 50: 1.0 GB. | Fit on a sample; project in one sequential pass: 4.9e11 operations for 768 to 64, about 1 to 2 s (derived). | **Dropped from v1** (ruling R2): v1 supports Matryoshka models only. On the void EmbeddingGemma 1 run truncation beat PCA at every size anyway. The layout's PCA *start* (`docs/ALGORITHMS.md`, part 6) is a different thing and stays. |
| **Scalar quantisation** (`int8`) | Hugging Face "Binary and Scalar Embedding Quantization": about 99.3% of retrieval score retained with rescoring; without rescoring it depends on the model (97% for mxbai-embed-large, 94.68% for e5-base-v2, 90.79% for all-MiniLM-L6-v2). Retrieval only. | 768: 3.8 GB (4 times smaller). | 3.0 to 4.8 times faster exact search in that article. | **Pending (P1).** See section 2. |
| **Binary codes with re-ranking** | Same article: 92.53% retained without rescoring, 96.45% with; model-dependent (74.77% for e5-base-v2). | 768 bits: 0.48 GB (32 times smaller). | 15 to 46 times faster search in that article. | **Not in v1.** Needs a second kernel and a rescoring pass, and has the largest quality spread. |
| **`f16` storage** | None found. | 7.7 GB. | No stable `f16` kernel. | **No.** Halving is not enough at 5M by 1,024 (10.2 GB), and the engine holds `f32`. |
| **Product quantisation** | None found for clustering or layout. | Tens of bytes per row. | Needs codebook training and asymmetric distance code. | **No.** A search-index technique; the engine may use it for its own neighbours and hand them over with `KnnGraph::from_parts`. |
| **Memory-mapped input** | No effect on quality. | Input is not resident. | Fine for a sequential pass; the cell join reads rows in scattered order and would page. | **Yes, for the reduction pass only** (`Machine::input_in_ram = false`). After it, every step works on the reduced copy in RAM. |
| **Chunked kNN** | cuML partitions into clusters for data larger than device memory, "at the cost of accuracy". | Scratch per thread only. | See `docs/PERFORMANCE.md`. | **Already the design** (`docs/ALGORITHMS.md`, part 4). |
| **Mini-batch k-means** | scikit-learn: "generally only slightly worse than the standard algorithm". | No saving here. | Fewer passes. | **No.** Partition training already runs on a sample. |
| **Fit on a sample, place the rest** | openTSNE's large-data example embeds 25,000 of 1,306,127 rows first and adds the rest from their neighbours in the sample; note that it then optimises all rows again, so it is a start, not the final map. `hdbscan`'s prediction guide advises to "retrain your model periodically to avoid drift". No published loss figures for topic maps. | Fit memory is bounded by the sample. | Fit cost is bounded by the sample; placing is one kNN query per row. | **Last resort** (ruling R4), after reduction. |

**How the reduction works.** `Reduction::None` or `Truncate(m)`. Every row is copied in blocks, cut to its first m
values, and re-normalised under cosine, giving an owned n by m `f32` working copy. All later steps use the working
copy. The reduction is stored in the model, so new rows go through the same truncation in `place`; no reduced copy of
the fitted rows needs storing, because truncation is a prefix of the stored vectors (ruling R8).

**Why reduce before sampling (ruling R4).** A sample drops rows, and with them the small topics: a topic of 50 rows in
5M has about 5 rows in a 10% sample, below any useful `min_cluster_size`, so it becomes noise in the fit and its other
45 rows are then placed as noise. Reduction keeps every row. Below the sampling threshold (`fit_cap`) every row is
used, even when nothing fits; the plan says so in its notes.

**What is not known.** Whether a map and clusters built at 256 or 128 dimensions match those built at 768 on the
owner's data. The published numbers are retrieval and task scores. Eval E1 measures it against the owner's gold
standard (see the eval results below).

**Worked case (computed).** 5M by 768 on the 16 GB server, input memory-mapped: a 256-dimension working copy is 5.1 GB,
working memory about 3.1 GB, scratch 0.5 GB; 8.7 GB in total. A full fit fits in memory without sampling.

## 2. The int8 working copy (P1, pending)

On the void EmbeddingGemma 1 run, per-dimension int8 stayed inside the seed floor (kNN recall 0.906 against 0.908; ARI
0.56 and 0.80 against the floor 0.57 to 0.61 and 0.79 to 0.87) while truncation to 256 fell outside it (0.43 and
0.74), at a quarter of f32's memory. It is being re-measured on EmbeddingGemma 2. If it holds, int8 enters v1 as the
first fallback before truncation. It needs no second kernel: blocks are de-quantised into the f32 scratch and go
through the same matrix multiply. It is not in the crate or the planner yet; nothing below depends on it.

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
| 2 | Memory | Peak = working copy + `bytes_per_row` x fitted rows + cores x (gathered 1,024-row block + 4,096-row cell + one 1,024 x 4,096 output block) x 4 bytes, plus one placement chunk (32,768 rows) when sampling. Working copy: the sample (fit x m x 4) when sampling; else n x m x 4 when truncating or when the input is not in RAM; else 0. Must be at most RAM less `reserve_bytes`. | 700 bytes per row, 2 GB reserve: **provisional** until S14 measures it |
| 3 | Full dimension | Used when rule 2 and the time budget hold. The gold-standard configuration. | |
| 4 | Matryoshka size | Else the largest size in `Hints::matryoshka_dims` that satisfies both, not below `min_dim`; the note compares the full dimension's need with the limit. | `min_dim` 256: **provisional** until E1 |
| 6 | Sampling | Above `fit_cap` rows: fit on `fit_cap` rows at the first size that fits; if none fits, the largest sample that fits at the smallest size (binary search, at least k + 1); place the rest. At or below `fit_cap` every row is fitted. | `fit_cap` 1,000,000: **provisional** until E3 |
| 7 | HDBSCAN path | Fitted rows at most `hdbscan_exact_below`: exact, else the graph path. | 30,000 (measured, S6 and S7) |
| 8 | Time | Seconds from operation counts: kNN (exact `2 f^2 m`; partitioned: training, assignment, join over `probes + 1` cells, refinement at a quarter of the kernel rate), the layout starts at `kernel_gflops`, two layouts at `epoch_core_seconds` per node and epoch, HDBSCAN at `pair_core_seconds` per pair (exact) or `graph_row_core_seconds` per row, one pass over the input at `copy_bytes_per_second`, placing the rest. `None` without a kernel rate; a budget without a rate is ignored with a note. | 1e-6, 4e-9, 1e-5 and 5e9: **provisional** until S14 |

Each rule that fires adds a `PlanNote { rule, value, limit, text }` with the two numbers it compared; a threshold at
its provisional default says so in the note. For example, from `cargo run --example plan -- 5000000 768 16 600`:

```text
rule 4: full dimension needs 835 s, budget 600 s; truncated to 512, min_dim 256 (provisional until E1)
rule 6: 5000000 rows, above fit_cap 1000000 (provisional until E3): fit on 1000000 rows, place the rest
```

With the input in RAM, truncation costs memory (a copy where the full dimension needs none), so only time can make it
worth it; with a memory-mapped input it shrinks the copy. A sampled fit at full dimension needs no copy of all rows
(the rest are placed chunk by chunk, read in row order), so above `fit_cap` the plan usually keeps full precision.

**Default per scale band**, as the rules produce it:

| Band | Plan |
|---|---|
| Fitted rows up to `exact_below` | Full precision, exact kNN, exact HDBSCAN. |
| Larger, and input plus working memory fit | Full precision, partitioned kNN, graph HDBSCAN. The gold standard. |
| Does not fit, or over the time budget, at full dimension | Matryoshka truncation to the largest size that does, then as above. |
| Still does not fit, or n above `fit_cap` | Fit on a sample (at the reduced size if needed), place the rest. |

**Placing the rest.** The sampled build draws a seeded sample of the non-excluded rows (a partial Fisher-Yates), fits
it, then places every other row with `place` in chunks of 32,768 rows in row order. A placement depends on its row
alone, so chunking changes nothing. The report says which rows were `Fitted`, `Placed` or `Excluded`; representatives
come from fitted rows. When the map is later stale, see `docs/TOPIC_MAPS.md`.

## 4. Eval results

*This section is filled by story S15 (evals E1 to E5). Until then, the thresholds marked provisional above have no
measured value.*
