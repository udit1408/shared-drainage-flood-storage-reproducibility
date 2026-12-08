# ADR-0012: Fused GPU kernels for soil infiltration and the drain network

- Status: accepted (2026-10-25, R1.5)
- Context: Two optional operators are written as plain `xp` array code.
  - Soil infiltration (ADR-0008) is about 25 element-wise operations per step, with two exponentials. On MLX at 1 M cells it costs about as much as an order-1 surface step. ADR-0008 named a fused or compiled form as the remedy.
  - The drain network sub-step (ADR-0010) is about 50 operations: gathers, scatters and element-wise terms. On MLX one `mx.compile` covers the element-wise parts, but every gather and scatter is still its own launch. On CuPy each operation is a launch from Python. The Gurugram network needs about 30–60 sub-steps per surface step with its node areas as given, so the per-sub-step cost sets the run time. ADR-0010 listed a fused kernel as not done in stage 1.
- Goal: cut the per-step cost on MLX and CUDA without changing results beyond float32 round-off. Each array-code path stays as the reference twin and as the NumPy path. Results with the features off must be unchanged.

## Decisions

1. **Infiltration: one kernel per step** (`kernels/infiltration_kernels.py`).
   - One thread per cell does the whole step:
     - the Newton correction of t_p;
     - the ponded increment P;
     - the loss I = min(h, P, room);
     - the compensated update of F;
     - the depth and momentum update.
   - Each threadgroup writes one partial sum of I·A_s. The volume is the sum of these partials, so the ledger differs from the reference only in summation order.
   - Metal uses `mx.fast.metal_kernel` with `metal::precise` exp and log. CUDA uses a CuPy `RawKernel`.
   - Parameters are read in one of three layouts, chosen once from the host parameters:
     - mode 0: every parameter is a scalar (one row);
     - mode 1: at most 256 distinct rows, indexed by a uint8 code per cell. This is the land-cover-class case. It reads 1 byte per cell instead of 20.
     - mode 2: one value per cell for each parameter.
   - In modes 0 and 1, f_c·dt and 1 − e^(−k dt) are computed for each row on the host in float64, once per dt. In mode 2 they are computed per cell in float32 (expm1 by Kahan's method on Metal).
   - The model and the cell-by-cell arithmetic are those of ADR-0008. Cells with no loss are returned bit for bit.
   - `SoilInfiltration(..., fused=None)` uses the kernel on MLX and CuPy with float32 state. `fused=False` forces the array code.
   - `mx.compile` of the array code was not used. ADR-0008 measured it at about half the uncompiled cost. The kernel is lower again: about one memory pass over 13 arrays.
2. **Drain network: four passes per sub-step** (`kernels/drain_kernels.py`).
   - Each stage of the reference sub-step ends in a sum over an incidence set: the inlets of a cell or node, the links of a node, or the return nodes of a cell.
     - The thread that needs a sum gathers it over a fixed incidence list (CSR, built once on the host).
     - There are no atomics.
     - Sums are taken in the order of the reference `bincount`.
     - Fused runs are bit-reproducible run to run.
   - The passes are:
     - **N, nodes:** finish the previous sub-step. This covers continuity (inlet volumes and link transfers), the outfall discharge (accumulated per outfall) and the surcharge above the rim (stored per node and accumulated). N is skipped on the first sub-step.
     - **A, touched cells and inlets:**
       - Each touched cell finishes the previous sub-step: its depth after inlet exchange and surcharge return, and its cumulative momentum scale.
       - Each inlet forms its weir/orifice request with the level-equalisation cap. It recomputes the other requests on its cell and on its node, applies the two donor limits, and stores its signed volume and its capture and backflow accumulators.
     - **B, links:** heads after the inlets; A and R at the mean end depth; the local-inertial update; the dry-end, flap-gate and capacity rules; the request q·dt.
     - **C, links:** the donor-volume limit against the donor node's other requests, then the transfer and the link flow.
   - The surface is carried on the touched cells (inlet and surcharge cells) through all sub-steps of one surface step. After the last sub-step, pass N runs once more. A final pass over all cells then:
     - writes h, hu and hv once. Touched cells get their final depth, and hu, hv are scaled by the product of the per-sub-step scales. All other cells are copied bit for bit.
     - writes partial sums of the per-element ledger accumulators. These are reduced once per surface step.
   - `DrainNetwork.advance(h, hu, hv, t, dt, n)` runs n sub-steps and returns the summed ledger volumes.
     - On the fused path, `step()` is `advance(n=1)`.
     - Otherwise `advance` makes n calls of `step`.
     - `CoupledChannelSurface` calls `advance` once per surface step when the network is fused. Otherwise it keeps the R1.4 loop.
   - `DrainNetworkSpec(fused_kernels=False)` forces the array code. The `compile_mlx` option still applies to it.
   - Fewer passes were measured and rejected. Two or three passes were tried, with nodes recomputing their links' transfers and inlets recomputing node and cell states. On the Gurugram network these are slower: node degree is up to 16 and up to 14 nodes share one cell, so the threads at those places take much longer than the rest.
   - A five-pass form with atomics was measured at the same speed or slower. Each MLX atomic output needs a zero fill, which is an extra launch.
3. **Metal binding constraints.**
   - A Metal kernel takes at most 31 buffers. The static per-network arrays are therefore packed into one float buffer and one int buffer, with their offsets in the integer parameter array.
   - MLX binds a one-element input in the constant address space. Every dynamic buffer passed to the drain kernels therefore has at least two elements.
4. **Defaults and switches.** Both kernels are on by default for float32 state on MLX and CuPy. `FLOODASTRA_METAL_FUSED=0` and `FLOODASTRA_CUDA_FUSED=0` turn them off, together with the other fused kernels. The test-only `--mlx-via-cupy` stand-in always uses the array code.

## Evidence

- **Twin tests** (`tests/parity/test_fused_infiltration_drains.py`). The figures below are the maximum of |difference| / max |reference| over each state array.
  - Infiltration, 20 000 cells, 200 steps, intermittent rain, varying dt, all three parameter layouts:

    | Comparison | MLX: h, hu, hv, F, t_p | MLX: volume | CUDA: h, hu, hv, F, t_p | CUDA: volume |
    |---|---|---|---|---|
    | fused vs reference, same backend | ≤ 2.3e-6 | ≤ 9e-9 | ≤ 2.3e-6 | ≤ 5e-9 |
    | fused vs NumPy | ≤ 2.1e-6 | ≤ 1.2e-8 | ≤ 2.1e-6 | ≤ 6e-9 |
    | reference vs NumPy, for scale | ≤ 2.1e-6 | ≤ 3e-9 | ≤ 2.0e-6 | ≤ 6e-9 |

  - Drain network, 120 nodes, 80 surface steps of 1–4 sub-steps:
    - The network mixes all three link codes and has two outfalls: one free with a flap gate, one with a tailwater and no gate, also run with `outfall_head_fn`.
    - It also has five nodes on one cell, a node with two inlets, sealed nodes, capacity caps, minor losses, surcharge and backflow.
    - States compared: h, hu, hv, node volume, link flow, overflow and outfall volumes.

    | Comparison | MLX: states | MLX: ledger | CUDA: states | CUDA: ledger |
    |---|---|---|---|---|
    | fused vs reference | ≤ 2.0e-6 | ≤ 8e-8 | ≤ 2.0e-6 | ≤ 5e-8 |
    | fused vs NumPy | ≤ 2.0e-6 | ≤ 2e-8 | ≤ 3.2e-6 | ≤ 3e-8 |
    | reference vs NumPy | ≤ 2.4e-6 | ≤ 9e-8 | ≤ 2.2e-6 | ≤ 4e-8 |

    - Surface + node + outfall volume is conserved to within 3e-9 relative, on every path.
    - Two fused runs are bit-identical.
    - Cells the network does not touch are returned bit for bit.
  - The same comparison on the Gurugram network (30 297 nodes, 37 538 links, `min_node_storage_area_m2=1`, 60 surface steps of 4 sub-steps, MLX) gives states within 2.9e-6 of the scale (reference vs NumPy: 1.3e-6) and ledgers within 1.1e-8.
- **Off-path identity.** A coupled NumPy run (rain, bank exchange, 300 steps) gives the same SHA-256 of h, hu, hv, 1D volume, 1D discharge and the ledger on R1.4 and on this branch. This holds with both features off, with infiltration on, with drains on, and with both on, because NumPy runs the reference.
  - On MLX the off path runs the same code as R1.4. Its surface kernels use atomics, so two runs of R1.4 already differ in the last bits (ADR-0008).
- **Tests:** Mac 279 passed, 1 skipped (272 existing + 7 new). DGX CI (CUDA, `--mlx-via-cupy`) at dd07203: 278 passed, 2 skipped (271 + 7).
- **Cost, MLX** (M3 Ultra; the GPU was shared with one or two long experiment runs; R1.4 and this branch were measured back to back):
  - Infiltration (`bench_surface_step.py --infiltration`, 1 M cells, order 1, per-cell parameters from two classes):

    | | Step, off | Step, on | Overhead |
    |---|---|---|---|
    | R1.4 | 1.17–1.21 ms | 2.57 ms | +1.36 to +1.40 ms (112–116 %) |
    | This branch | 1.21 ms | 1.39–1.41 ms | +0.18 to +0.20 ms (15–17 %) |

  - Drains, synthetic Gurugram-sized tree (`bench_coupled.py --drain-links 30000`, 1 M cells, one sub-step per 0.5 s step):

    | GPU load | R1.4, drains on / off | This branch, drains on / off |
    |---|---|---|
    | lighter | 1.19–1.23× (+0.52 to +0.65 ms on 2.78–2.83 ms) | 1.12–1.13× (+0.34 to +0.37 ms) |
    | heavier | 1.23–1.30× | 1.10–1.15× (+0.50 to +0.71 ms on 4.59–4.82 ms) |

  - Drains, Gurugram network coupled to the 1 M-cell mesh (`bench_coupled.py --drain-npz`, 31 sub-steps per 0.5 s step): R1.4 31.2–31.5 ms per step against 4.64–4.73 ms off (6.7×); this branch 9.9–10.0 ms against 4.59–4.62 ms (2.2×).
  - Drain operator alone (`bench_drain_network.py --substeps`):
    - Gurugram network, 31 sub-steps: 27.0–27.4 ms → 4.4–4.5 ms per surface step. Under heavier load the branch measured 7.3–7.5 ms.
    - Synthetic tree, one sub-step including the write-back: 1.77–1.99 ms → 0.71–1.24 ms.
- **Cost, CUDA** (GB10, DGX 1; the GPU was running the experiment queue at about 85 % utilisation, so the figures spread widely):
  - Infiltration, 1 M cells:

    | Run | R1.4 overhead | This branch overhead |
    |---|---|---|
    | quieter | +1.37 ms on 1.32 ms (104 %) | +0.34 ms on 1.62 ms (21 %) |
    | minimum of 4 | +2.82 ms on 2.73 ms (103 %) | +0.56 ms on 2.78 ms (20 %) |

  - Drains, synthetic tree, coupled, drains on / off:

    | Run | R1.4 | This branch |
    |---|---|---|
    | quieter | 1.32× | 1.03× |
    | minimum of 4 | 1.53× | 1.34× |

  - Drains, Gurugram network coupled (31 sub-steps): 99–124 ms → 7.4–13.6 ms per step.
  - Drain operator alone, Gurugram network: 1.43 → 0.10 ms per sub-step, which is 44 → 3.1 ms per surface step. The R1.4 path on CuPy is bound by Python-side launches.

## Consequences

- Targets:
  - Infiltration overhead is at most 20 % on MLX (measured 15–17 %). On CUDA it is about 20 %.
  - Drains-on / drains-off is at most 1.4× on the Gurugram-sized synthetic benchmark (`--drain-links 30000`) on both backends. R1.4 already met that bound on MLX, at 1.2–1.3×.
  - On the real Gurugram network with its node areas as given (31 sub-steps per 0.5 s step), the ratio is about 2.2× on MLX, down from 6.7×. At 4 dependent launches per sub-step, each 20–40 µs on a shared Apple GPU, the drain network adds about 0.15 ms per sub-step. Fewer sub-steps reduce it in proportion; ADR-0010 lists the node-storage choices that set the sub-step count.
- GPU results with either feature on change at float32 round-off relative to R1.4. NumPy results are unchanged bit for bit. A merge is a minor release under `RELEASES.md` (speed within tolerance).
- The engine state and checkpoint arrays are unchanged: `SoilInfiltration.state_arrays()` and `DrainNetwork.device_arrays()`.
- A driver that calls `DrainNetwork.step` once per sub-step still gets the fused kernels, but it also pays one full-array write-back per call. It should call `advance` once per surface step instead.
- The kernels hold two copies of the arithmetic: the array code and the kernel source. A change to either physics model must change both. The twin tests fail when they disagree.
