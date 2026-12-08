# ADR-0016: Fused multistep kernel for the explicit 1D network

- Status: proposed (2026-10-27, branch `feat/r1.6-lts`)
- Context: `network1d.step` is about 30 array operations per sub-step. With the Courant sub-step on short links, Navsari needed about 680 sub-steps per surface step (76 ms per step) and about 150 per LTS macro step; the DGX coupled step was 5.6 ms against 4 ms for the 2D step (PRODUCTION_STATUS).

## Decisions

1. `kernels/network_fused.py`: one launch runs all n sub-steps of a surface step in ONE threadgroup (block) of up to 1024 threads (CUDA: capped by the kernel's register limit). Each sub-step is five barrier-separated passes: node levels (binary search in the volume table), link momentum (local inertial, semi-implicit friction, optional advection, Froude cap, structures), donor limit, limited flows, continuity with fixed-level nodes. Node sums are gathers over a CSR incidence list: no atomics, bit-reproducible.
2. `n1.advance(arr, state, dt, n, ...)` selects it on MLX / CuPy float32; `CoupledChannelSurface(network_fused=None)` uses it when available, `False` keeps the R1.5 loop.
3. Fixed-level nodes take lerp(level(t), level(t + dt), (k + 1) / n) at sub-step k; the R1.5 loop evaluates the level series at each sub-step. They agree whenever the series is linear over the surface step.

## Evidence

- `tests/parity/test_network_fused.py` (MLX, CUDA on GB10 and RTX PRO 4000): all structure kinds, advection on/off, conveyance tables and Froude cap, upwind and max face levels; volumes within 2e-6 and flows within 5e-5 of the step loop; bit-identical reruns; mass to 2e-6; a 3,000-node network at full block size.
- Navsari 200 wet steps (unmerged network, Mac, GPU shared): 21.2 -> 9.7 ms per step (2.2x); with the 2 m merged network the 1D share of an LTS macro step is about 1.7 of 22.7 ms.
- One threadgroup runs on one GPU core: about 0.19 ms per sub-step for 6,499 links. The fused kernel removes the launch overhead, not the sub-step count; the semi-implicit solver (ADR-0018) removes the count.
