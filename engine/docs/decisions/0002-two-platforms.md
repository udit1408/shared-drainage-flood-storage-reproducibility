# ADR-0002: Two platforms, one result (macOS MLX and DGX CUDA)

- Status: accepted (2026-10-22)

## Decision

FloodAstra+ supports three array backends behind one backend interface:
- NumPy (float64 reference)
- MLX (macOS, Apple silicon)
- CuPy with optional dedicated CUDA kernels (NVIDIA DGX, aarch64, CUDA 13)

Rules:
- Components receive a backend object; they never import a backend directly.
- Fused or dedicated kernels (Metal, CUDA) are optional accelerators behind flags. Each has a backend-neutral reference twin, and tests compare the two.
- A feature is done only when its tests pass on NumPy, MLX and CUDA.

Parity criteria (same inputs and prepared state, float32 state):
- maximum depth difference ≤ 2 mm; depth RMSE ≤ 1e-5 m
- identical wet classification at 0.05 m
- mass-residual ratios agree within 1e-5

## Machines

- Mac: M3 Ultra, 512 GB. Development and large single runs.
- DGX spark-6ab9: GB10, 121 GB, CUDA 13. Batch queue and CUDA performance work.
