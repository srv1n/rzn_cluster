# Contributing

Thanks for your interest in contributing to `rzn_cluster`.

## Ground rules

- The design is `docs/SPEC-v1-fable.md`; section 12 holds the owner's latest rulings and overrides the rest.
- Three dependencies only: `matrixmultiply`, `rayon`, `tracing`. No system libraries, no `build.rs`, no features.
- No `unwrap`, `expect` or `panic!` outside tests (denied by lint). `unsafe` lives only in `src/linalg.rs`.
- Minimum Rust version is the `rust-version` in `Cargo.toml`; CI checks it.

## Common commands

```bash
cargo fmt
cargo clippy --all-targets -- -D warnings
cargo test
cargo deny check
```

Heavy tests and timings are `#[ignore]`d and run with `cargo test --release -- --ignored <name>`.

## Reference fixtures

`tests/reference/` holds the Python scripts that write the reference fixtures (raw little-endian `f32`/`u32` files
with a one-line text header) and the small fixtures themselves. Regenerate with
`python3 tests/reference/make_fixtures.py` (needs `numpy` and `scikit-learn`).

## Pull requests

- Keep changes focused and well-scoped.
- Add tests for new behaviour; correctness bars are in section 6 of the spec.
- Measured numbers go in `docs/PERFORMANCE.md` with machine, commit, date and command.
