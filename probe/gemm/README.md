Probe for SPEC-v1 §6: K-Means assignment shape (100k x 768 against 1,000 centroids, f32).
`python3 numpy_probe.py` (numpy on Accelerate) and `cargo run --release` (hand loop, matrixmultiply, gemm).
Results on an M1 Pro, 10 Dec 2026, are in docs/SPEC-v1.md §6.
