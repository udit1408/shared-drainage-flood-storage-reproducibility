# ADR-0005: Performance and parity targets (Mac MLX and DGX CUDA)

- Status: proposed (2026-10-22)

## Context

The explicit finite-volume solver is **memory-bandwidth bound**: each step streams cell and edge arrays. Peak memory bandwidth differs by hardware:
- Mac M3 Ultra: about 800 GB/s
- DGX GB10: about 270 GB/s (LPDDR5X)

So the Mac may stay faster per single run even when both are well optimised. The DGX adds CUDA, an independent machine for batch queues, and parallel throughput across many runs.

## Decision

1. **"At par" means identical results** (ADR-0002 parity criteria on every merge) **and equally efficient code**: each backend should reach a similar fraction of its own achievable memory bandwidth. Wall time is not expected to be equal.
2. **Efficiency target:**
   - ≥ 50% of measured achievable bandwidth (STREAM-like probe on each machine) for the surface step at ≥ 1 M cells
   - ≥ 60% after the fused kernels land
3. **Benchmarks tracked per commit** (`benchmarks/`):
   - kernel micro-benchmarks (edge flux, sources, scatter, pipe step)
   - full step at 0.1 / 1 / 5 / 15 M cells
   - Gurugram 24 h event
   - reported as cell-updates per second, GB/s achieved, % of probe bandwidth and wall time
   - an alarm on regressions > 10%
4. **Optimisation backlog, in order of expected gain:**
   1. Keep everything on the device: compute the time step and diagnostics on the GPU; sync with the host only at output times.
   2. Fuse per-step operations into few kernels: port the DGX dedicated CUDA kernels (measured 1.74× on Gurugram) and the Metal fused source loop; use `mx.compile` / CUDA graphs.
   3. Active-cell set: skip dry regions (large gains in urban events, where most cells are dry most of the time).
   4. Mesh reordering (space-filling curve / reverse Cuthill–McKee) for memory locality of edges and cells.
   5. Structure-of-arrays layout, float32 state with compensated accumulation (already used for rainfall), float64 only for mass ledgers.
   6. Asynchronous, compressed output writing.
5. Every optimisation is opt-in until it passes the full parity and regression suite. Each fused kernel keeps a reference twin.

## Current evidence

- Gurugram 24 h: MLX 277 s; DGX generic CuPy 670 s; DGX dedicated kernels 384 s; maximum depth difference 1.5 mm, identical wet mask.
- FloodAstra+ (2026-10-22): 117 tests pass on macOS; 104 pass on the DGX, where the 13 skipped are MLX-only legacy tests to be made backend-generic. The CUDA scatter-add bug was found and fixed by the new parity test.
