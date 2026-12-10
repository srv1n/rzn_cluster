Probe for the kernel decision (SPEC-v1-fable 2.2, 4.2; story S1): the k-means assignment shape (100k x 768
against 1,000, f32) through a hand loop, `matrixmultiply` and `gemm` 0.19, both with their own threading
(`own`) and as single-threaded kernels inside a Rayon loop over row blocks (`blocks [rows]`, run with
`MATMUL_NUM_THREADS=1`). `python3 numpy_probe.py` is numpy on Accelerate.
Results are in docs/PERFORMANCE.md; raw logs of the M1 Pro rounds are in runs/.
