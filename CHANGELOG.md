# Changelog

All notable changes to this project will be documented in this file.

## Unreleased

## 0.4.0 (11 Dec 2026)

- Speed/quality presets: `Quality { Draft, Standard, Thorough }` (`TopicMapParams::preset` and the step
  parameters' `preset`). `Draft` is the default; products that show clusters to users should use `Standard`.
  Every value a preset sets can be changed.
- kNN: a 2-probe cell search seeds candidate lists, then NN-Descent improves them (`KnnParams::pool`). Rows of
  1,024 values or more are searched on 1-bit codes (Draft, Standard), and Thorough uses int8 codes. Lists are
  re-ranked on the full vectors. New fields: `codes`, `bits_pool`, `bits_min_dim`, `code_dims` and `rerank`.
- int8 working copy (`Reduction::Int8`): its scales are fixed at fit time and stored in the model
  (`MODEL_FORMAT_VERSION` 2; version 1 still loads). The planner tries full, then int8, then Matryoshka 512, then
  sampling.
- HDBSCAN: `min_cluster_size` is now an `Option`, and by default scales with n (round(n / 3,000), clamped to
  10..=100). The selection options of `hdbscan` 0.8 are now available: `max_cluster_size`,
  `cluster_selection_epsilon`, `cluster_selection_epsilon_max`, `allow_single_cluster` and `alpha`.
  `topic_map` caps any cluster at half the rows (`max_cluster_share`, 0.5).
- Layouts: `Draft` runs 80 epochs for the 2-D map. The clustering space keeps 200 epochs in every preset.
- Defaults changed:
  - `StalenessThresholds::max_placed_share` is 0.02;
  - `dup_eps` is 0, now measured rather than assumed;
  - the planner's memory and time constants are the measured values.
- Docs: `docs/BENCHMARKS.md` covers public data (DBpedia 1M x 1536, arXiv 2.25M x 768), the presets, Matryoshka
  with 1-bit codes, and the HDBSCAN guard. `README.md` is rewritten in plain language.

### Also in 0.4.0: the v1 rewrite (never released on its own)

- Docs: `README.md` quickstart (a doc test), rustdoc examples on the public functions, `docs/TOPIC_MAPS.md` (the
  engine guide, replacing `docs/TOPIC_MINING.md`), `docs/SCALE.md` (the survey, the planner's rules, eval results
  to come), `docs/ALGORITHMS.md` restructured by part, and seven examples under `examples/`.
- One call, `topic_map`, plans for the machine (`plan`, `Machine::detect`, `calibrate`), builds the map, clusters,
  tree and representatives, and returns a `MapModel`; `place` and `staleness` put new rows on a fitted map.

- v1 rewrite (see `docs/SPEC-v1-fable.md`): the old source, its 153-crate dependency tree, `build.rs`,
  `.cargo/config.toml`, BLAS features and the duplicated docs are gone. Dependencies are `matrixmultiply`, `rayon`
  and `tracing`.
