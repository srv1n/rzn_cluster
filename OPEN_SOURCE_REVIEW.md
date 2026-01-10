# Open-Source Readiness Review: `rzn_cluster`

Date: 2025-12-28  
Scope: Documentation quality, repo hygiene, code quality, architecture, and performance - with an emphasis on using this crate for *topic discovery* from sentence/document embeddings (e.g., clustering Reddit posts/threads).

This document is intentionally opinionated and practical. It's meant to be used as a checklist for turning this repo into a clean, trustworthy open-source project and making it easy for others to apply it to "topical understanding" workflows.

---

## 1) What the crate currently is (and isn't)

### What it *is*
- A Rust library that exposes:
  - **Clustering**: HDBSCAN (via `petal-clustering`), K-means + GMM (via `linfa`).
  - **Dimensionality reduction / embedding**: a **UMAP-like** workflow built from **HNSW k-NN graph construction** (`hnsw_rs`) + **annembed**'s embedding optimizer.
  - **Vector utilities**: distances + normalization + standardization.

### What it *is not*
- It does **not** create text embeddings (no tokenizer / transformer / API integration).
- It does **not** label topics ("sleep training", etc.) - it outputs clusters; labeling is a downstream step.
- It does **not** provide an end-to-end topic modeling pipeline (ingest -> embed -> cluster -> label -> export), though it can be the core computational piece.

**Open-source implication:** the docs should clearly frame the crate as "clustering + dimensionality reduction for pre-computed vectors", and provide recipes for the topic-mining use case.

---

## 2) Immediate "before open-sourcing" checklist (P0)

These are the items that most affect trust and onboarding.

### P0.1 - Make the README accurate and runnable
Current README content appears to describe APIs/parameter structs that don't exist (e.g. `UMAPParams`, `HDBSCANParams`, `GMMParams`, `KMeansParams`, etc.). This is the single biggest open-source blocker because new users will copy/paste and immediately fail.

**Recommendation:**
- Rewrite `README.md` to:
  - Use only real APIs/types (`perform_dimension_reduction*`, `DimensionReductionParamsBuilder`, `hdbscan_clustering`, `kmeans_clustering`, `gmm_clustering`).
  - Include at least one "topic discovery" oriented example (see section 6).
  - Keep deeper content in rustdoc or `docs/`.

### P0.2 - Ensure a real license file exists
`Cargo.toml` declares `license = "MIT"`, but the repo should include a `LICENSE` file (or `LICENSE-MIT` / `LICENSE-APACHE` etc.).

**Recommendation:**
- Add `LICENSE` (MIT text) and ensure the copyright line is correct.

### P0.3 - Add CI for "it builds on a clean machine"
At minimum:
- `cargo fmt --check`
- `cargo clippy --all-targets`
- `cargo test`

**Recommendation:**
- Add a GitHub Actions workflow for Linux + macOS.
- Decide what "supported platforms" means (see section 5 re: BLAS/LAPACK).

### P0.4 - Remove or quarantine internal/tooling docs
Files like `CLAUDE.md` are useful internally, but can confuse users or imply the project is maintained by a specific tool.

**Recommendation:**
- Either remove it, or replace with a neutral `DEVELOPING.md` / `CONTRIBUTING.md` and (optionally) a small "AI assistance" note.

### P0.5 - Tighten dependency surface + compile time
Large/unused dev dependencies drastically increase build time and CI cost. Keep the dependency graph lean and feature-gated.

**Recommendation:**
- Remove unused deps and gate optional demos behind features (details in section 7).

---

## 3) Public API review (ergonomics + correctness)

### 3.1 Data type choice: `Vec<Vec<f64>>` is convenient but costly
For embedding workloads (e.g., 768-d sentence embeddings), `Vec<Vec<f64>>` has two major issues:
- **Memory overhead**: lots of small heap allocations; `f64` doubles memory vs typical `f32` embeddings.
- **Performance**: non-contiguous memory hurts cache locality and SIMD opportunities.

**Recommendation (non-breaking path):**
- Keep existing APIs for now, but introduce *additional* APIs that accept contiguous matrices:
  - `ndarray::ArrayView2<f32/f64>` (or `Array2`)
  - or `&[f32]` / `&[f64]` with explicit `(n_rows, n_cols)`
- Provide conversion helpers and document the tradeoffs.

**Recommendation (breaking / v0.2+):**
- Pick a primary representation (often `f32` contiguous) and treat `Vec<Vec<_>>` as convenience only.

### 3.2 "Outliers are 0" semantics are inconsistent across algorithms
The docs suggest `assignments` uses `0` for outliers, but:
- K-means/GMM naturally produce cluster IDs starting at `0`.
- HDBSCAN outlier labeling should not collide with legitimate cluster IDs.

**Recommendation:**
- Change `assignments` to `Vec<Option<usize>>` (preferred) or `Vec<isize>` with `-1` for outliers.
- Alternatively, keep `Vec<usize>` but add a `const OUTLIER_LABEL: usize` **and** remap other cluster IDs to avoid collisions.

### 3.3 Parameter passing: too many positional args
Functions like:
- `hdbscan_clustering(data, min_cluster_size, min_samples, epsilon, alpha)`
are easy to call incorrectly and hard to extend without breaking signatures.

**Recommendation:**
- Introduce parameter structs + builders:
  - `HdbscanParams { ... }`
  - `KmeansParams { ... }`
  - `GmmParams { ... }`
- Keep the existing functions as convenience wrappers to avoid breakage.

### 3.4 Error types: avoid `anyhow::Result` in the public API (optional but recommended)
`anyhow` is great for binaries, but for libraries it hides the error surface from downstream users and makes matching on errors harder.

**Recommendation:**
- Export a crate-level `Error` (via `thiserror`) and use `Result<T, Error>`.
- Internally you can still use `anyhow`-style context, but return typed errors at the boundary.

---

## 4) Code structure and maintainability

### 4.1 Consolidate duplicate validation logic
Both clustering and dimensionality reduction have near-identical `validate_data` logic.

**Recommendation:**
- Move to a shared internal module (e.g., `src/validate.rs`) and reuse.
- Consider a "validated dataset" wrapper:
  - `ValidatedData { nrows, ncols, data: ... }`
  - validate once, reuse across steps.

### 4.2 Clarify "UMAP-inspired" vs "UMAP" wording
The implementation uses HNSW + annembed. That can be "UMAP-like", but it is not the reference UMAP algorithm.

**Recommendation:**
- Be precise in naming:
  - "graph-based embedding"
  - "UMAP-like embedding (HNSW kNN + annembed optimizer)"
- Add a short "how it works" diagram in docs.

### 4.3 Examples: keep them clean and idiomatic
Examples are valuable for open source. A few improvements:
- Avoid long chatty headers; prefer a short description + what file it generates.
- Prefer `?` over `.unwrap()` in examples.
- Keep example output files in a dedicated directory (`examples/output/`) to avoid clutter.

---

## 5) Platform/build portability (BLAS/LAPACK reality)

This is a common open-source failure mode: "works on my Mac, fails everywhere else."

### 5.1 macOS Accelerate linking
Many LAPACK/BLAS consumers on macOS require linking the Accelerate framework.

**Recommendation:**
- Link Accelerate only when `target_os = "macos"`.
- Document what users must do on Linux/Windows (see below).

### 5.2 Linux support: choose a story
On Linux, users typically need one of:
- system OpenBLAS (`openblas-system`)
- bundled OpenBLAS (`openblas-static`)
- MKL (more complex licensing and setup)

**Recommendation:**
- Provide features like:
  - `openblas-system`
  - `openblas-static`
- Document build prerequisites (apt/yum packages etc.) and link to upstream crates used.

### 5.3 Document supported toolchains (MSRV)
You have `rust-version = "1.70"`.

**Recommendation:**
- Decide if you actually want to support 1.70 as MSRV (it increases maintenance cost).
- Add CI to enforce MSRV (or bump it to something more current).

---

## 6) "Topical understanding" (embeddings -> clusters -> topics) guidance

To make this repo useful for the scenario you described (e.g., "cluster Reddit parenting posts into topics like sleep training"), add documentation that explains a recommended pipeline and the tradeoffs.

### 6.1 Suggested pipeline (practical)
1. **Collect texts** (post, comment, thread, chunk).
2. **Embed** using a sentence embedding model (outside this crate).
3. **(Optional) Normalize** embeddings (especially for cosine similarity).
4. **Dimensionality reduction** to 2-10 dims for clustering stability/visualization.
5. **Cluster** (HDBSCAN is often best for "unknown #topics").
6. **Label topics**:
   - Top n-grams via TF-IDF per cluster, OR
   - Keyphrase extraction (e.g., KeyBERT), OR
   - LLM summarization of representative samples (careful with privacy).
7. **Iterate** on parameters and preprocessing.

### 6.2 What to document (concretely)
- When to cluster at the thread vs post vs chunk level.
- Which distance metric is recommended for embeddings (often cosine).
- Why HDBSCAN tends to work well for topic mining.
- How to pick:
  - `min_cluster_size` / `min_samples`
  - `k_neighbors` for the kNN graph
  - sampling strategies for large corpora
- How to interpret outliers (noise) and whether to reassign them.

### 6.3 Add a runnable "topic mining" example
Even without an embedding model, you can include a synthetic or "pre-baked embeddings" demo that:
- loads vectors + text strings from a small CSV/JSON
- runs dim-reduction + HDBSCAN
- prints each cluster with a few representative texts

This is the single best artifact for open-source adoption.

---

## 7) Performance review (what matters at 10K-1M embeddings)

### 7.1 Remove avoidable cloning + allocations
In `perform_dimension_reduction_with_params`, avoid cloning the entire dataset when you can pass references. For large N, cloning dominates runtime and memory.

**Recommendation:**
- Build `Vec<(&Vec<f64>, usize)>` directly from references into the input slice.
- Only allocate when truly required by an API boundary.

### 7.2 Prefer `f32` for embeddings (usually)
Most embedding models output `f32`. Converting to `f64` doubles memory and can reduce throughput.

**Recommendation:**
- Consider `f32` as a first-class supported type and document precision tradeoffs.

### 7.3 Expose knobs that control time/memory
For HNSW:
- `ef_construction`, `max_connections`, `k_neighbors`, `nb_layers`

For embedding optimizer:
- `nb_grad_batch`, `nb_sampling_by_edge`, `grad_step`, etc.

**Recommendation:**
- Provide "profiles" in docs:
  - `fast_preview`
  - `balanced`
  - `high_quality`

### 7.4 Add benchmarks (Criterion)
Unit tests validate correctness; they don't protect performance.

**Recommendation:**
- Add `benches/` with:
  - dim reduction timing vs (N, D, k)
  - HDBSCAN timing vs (N, D)
  - memory usage notes

---

## 8) Documentation strategy (how to make docs trustworthy)

### 8.1 Source of truth: rustdoc + examples that compile
The most reliable docs in Rust are those that compile as doctests.

**Recommendation:**
- Put "how to use" examples in rustdoc where possible.
- Keep README short and link to:
  - docs.rs
  - `API.md` / `ALGORITHMS.md` (but only if kept accurate)

### 8.2 Remove or rewrite stale docs
Some Markdown docs appear to be generic/templated and don't match the actual API (parameter names, types, complexity claims).

**Recommendation:**
- Either:
  - rewrite them to reflect current code, or
  - delete them and rely on rustdoc + a small `docs/` section.

---

## 9) Suggested repo layout for open source

If you want to grow this project:
- `src/` library code
- `examples/` runnable demos
- `docs/` (optional) architecture + "topic mining" walkthroughs
- `.github/workflows/ci.yml`
- `LICENSE`
- `CONTRIBUTING.md`
- `CODE_OF_CONDUCT.md`
- `CHANGELOG.md`

---

## 10) Proposed roadmap (actionable)

### Phase 1 - Open-source baseline (1-2 days)
- [ ] Fix `README.md` to match real API (and add a topic-mining example)
- [ ] Add `LICENSE`
- [ ] Add CI (fmt/clippy/test) on Linux + macOS
- [ ] Decide on portability story for BLAS/LAPACK (document it)
- [ ] Remove stale docs or mark them clearly as outdated

### Phase 2 - API ergonomics (v0.2)
- [ ] Parameter structs/builders for clustering algorithms
- [ ] Fix outlier assignment semantics (`Option<usize>` or `-1`)
- [ ] Add `ArrayView2`/contiguous input APIs
- [ ] Add `cosine distance` support end-to-end (esp. for embeddings)

### Phase 3 - Scale + quality
- [ ] Benchmarks + perf regression guardrails
- [ ] Better sampling / large dataset support
- [ ] Optional "topic labeling" helpers (TF-IDF / keyphrases) or a separate crate

