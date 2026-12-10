# Changelog

All notable changes to this project will be documented in this file.

## Unreleased

- Docs: `README.md` quickstart (a doc test), rustdoc examples on the public functions, `docs/TOPIC_MAPS.md` (the
  engine guide, replacing `docs/TOPIC_MINING.md`), `docs/SCALE.md` (the survey, the planner's rules, eval results
  to come), `docs/ALGORITHMS.md` restructured by part, and seven examples under `examples/`.
- One call, `topic_map`, plans for the machine (`plan`, `Machine::detect`, `calibrate`), builds the map, clusters,
  tree and representatives, and returns a `MapModel`; `place` and `staleness` put new rows on a fitted map.

- v1 rewrite (see `docs/SPEC-v1-fable.md`): the old source, its 153-crate dependency tree, `build.rs`,
  `.cargo/config.toml`, BLAS features and the duplicated docs are gone. Dependencies are `matrixmultiply`, `rayon`
  and `tracing`.
