# K-Means assignment shape: n points x d dims against k centroids, f32. Prints GFLOP/s.
import numpy as np, time, sys
n,d,k = 100_000, 768, 1000
rng=np.random.default_rng(7); X=rng.standard_normal((n,d),dtype=np.float32); C=rng.standard_normal((k,d),dtype=np.float32)
X@C.T
for _ in range(3):
    t=time.perf_counter(); D=X@C.T; dt=time.perf_counter()-t
    print(f"numpy+Accelerate sgemm {n}x{d}x{k}: {dt*1000:.0f} ms, {2*n*d*k/dt/1e9:.0f} GFLOP/s")
