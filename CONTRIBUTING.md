# Contributing

Thanks for your interest in contributing to `rzn_cluster`.

## Development setup

- Rust 1.70+ (MSRV)
- Recommended: stable toolchain

## Common commands

```bash
cargo fmt
cargo clippy --all-targets
cargo test
```

## Examples

```bash
cargo run --example hdbscan_demo
cargo run --example topic_mining_demo
```

Example PNGs are written to `examples/output/`.

## Pull requests

- Keep changes focused and well-scoped.
- Add tests for new behavior where possible.
- Update documentation if the public API changes.
