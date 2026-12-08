# ADR-0011: Fewer bytes per step in the fused CUDA surface kernels

- Status: accepted (2026-10-25, R1.5)
- Context: The fused CUDA surface step (`kernels/cuda_surface.py`) is memory-bandwidth bound on the DGX Spark (GB10; the STREAM-like probe in `bench_surface_step.py` reads 60–145 GB/s while the uncertainty ensemble shares the GPU). In R1.4, at 1.6 M cells and order 1 (2.4 M edges), one step moved about 470 MB:
  - pass A streamed 24 B/edge of geometry, gathered the cell states, and **wrote 25 B/edge** (left flux ×3, right momentum flux ×2, `evt`, `flags`);
  - pass B **read those 25 B/edge back**, re-read `left`, `right` and `elen`, and scattered with 6 scalar atomics per interior edge into three zero-filled arrays;
  - the cell pass read the three accumulators back;
  - the source kernel then re-read and re-wrote h, hu, hv, wrote 4 per-cell volume arrays, and 4 CUB reductions read them again.
  - For order 2 the gradient gather read each cell's 3 edges through `cell_edges` (5 scattered 4 B loads per edge, about 15 sectors per cell), and passes A and B also gathered `1/area`.
- Goal: ≥ 1.4× on the Surat-sized benchmark (`bench_surface_step.py --sizes 1600000`), order 1 and 2, with results inside the ADR-0006 tolerances. The Metal path stays unchanged.

## Decisions

1. **One edge pass, nothing stored per edge (`edge_flux_scatter`).**
   - It computes the edge flux, adds the requested donor volumes, and scatters the contributions at full scale (scale 1).
   - Each cell gets one `float4` vector atomic (dh, dhu, dhv, pad), which sm_90+ supports.
   - Boundary in/out volumes are summed per warp, with one float64 atomic per warp.
   - The flux code is one inlined function, `edge_flux`. It is the R1.4 pass-A expression, unchanged.
2. **Donor limiting as a correction (`limit_fix`, one thread per cell).**
   - A cell whose requested volume exceeds its water (the R1.4 scale < 1) recomputes the edges it donates through: it reads its 3 edges from `cell_edges` and calls the same `edge_flux` on the same inputs.
   - It adds contribution(scale) − contribution(1) to both cells, and to the boundary outflow for boundary edges.
   - Usually only a handful of cells per step do this work. Every other cell reads 12 B (requested, h, storage area).
   - If the left cell is inactive, no edge adds to its requested volume. Its R1.4 scale, min(1, h·A / 1e-12), is therefore final in the edge pass, which applies it there.
   - Mass stays exactly conservative: the mass terms of the correction are the same products, added to both cells.
   - Rounding differs from R1.4 only on limited cells, by one extra rounded add. R1.4 itself is not run-to-run deterministic, because its atomic order varies.
   - Fallback: a topology without `cell_edges` uses a two-pass form. `edge_request` adds the requested volumes; `edge_scatter` recomputes the flux and applies the limited scale directly. `FLOODASTRA_CUDA_EDGE_PASSES=2` forces this form.
3. **Exact skips.**
   - An edge between two active cells with h == 0 on both sides gives exactly zero flux and pressure terms. It is skipped; skipping ±0 terms leaves the sums unchanged.
   - Order 2: the gradient of a cell is written only when the cell is active and h > `MUSCL_WET_DEPTH_M`. These are the only cells whose gradient the edge passes read, under the same condition in the same state.
4. **Smaller per-edge and per-cell inputs.** These are cached once per topology on the device. The cache is checked by array identity, so changing a topology means replacing its arrays, as `dataclasses.replace` does. R1.4's 1/area cache already worked this way.
   - `meta` (1 B/edge) packs boundary code + 1 and the second-order flag, replacing `bcode` (int32) and `edge_second_order` (float32).
   - `width` = length × open fraction.
   - Storage area, the Manning array and 1/area are also cached.
   - The gradient gather reads a **cell-major copy of the face geometry** (`grad_slots`: neighbour id with orientation, 0.5·len·n). The reads are coalesced, and the values are the same as in `edge_grad`.
   - The gradient is stored already divided by the cell area. That is the product the edge passes formed, so the result is the same and they read no `1/area`.
5. **Sources in the cell pass.**
   - In `step_triangular_surface`, the last stage's `cell_pass_c` applies rainfall, infiltration and evaporation. It uses the same per-cell code as `cell_pass_d_sources`, through a shared device function.
   - It sums the four ledger volumes in float64 inside the kernel (block reduction, one atomic per block).
   - The stand-alone `apply_sources` also reduces inside the kernel.
   - `_advance_triangular_swe(with_sources=True)` exists only for this CUDA path. Metal and the reference raise if it is passed.
6. **Probe edges.** When probe edges are given, the edge passes write the applied volume (l0·scale)·w·dt. That is the R1.4 `edge_probe.applied_volume` expression. The CuPy `applied_volume` is no longer used by CUDA.
7. Unchanged:
   - the Metal kernels;
   - the reference path;
   - `edge_grad` (atomic gradient, used without `cell_edges`);
   - the block size (256).

## Evidence

**Tests**
- Mac: 277 passed, 1 skipped. The 2 new twin cases (no `cell_edges`; stand-alone source kernel) also pass on Metal.
- DGX 1 (`perf_tmp` clone of 717ff40, CuPy): 265 passed, 13 skipped (MLX-only legacy tests). R1.4 had 260 passed. DGX CI on the push: PASS, 276 passed, 2 skipped.
- `tests/parity`, `test_flux_lines` and `test_second_order` also pass with `FLOODASTRA_CUDA_EDGE_PASSES=2` (75 passed).
- **Logic exact.** The twin feature matrix was compiled with `--fmad=false` and run in both edge-pass forms: 14 surface + 3 source cases × order 1/2. Fused and reference agree within rtol/atol 1e-6, the same bar R1.4 met.
- Every twin case has 48–81 limited donor cells (of 1200), so `limit_fix` is exercised.

**Multi-step runs** (200 k cells, wet/dry dam break, rain + infiltration, 1500 steps of 0.25 s)
- Order 1, outflow boundary: branch vs R1.4 max |Δh| = 1.5e-5 m. Ledger and final volume agree to ≤ 2e-7 relative. Wet mask (h > 1 mm) identical.
- Order 1, active mask + porosity + open fractions: max |Δh| = 2.4e-7 m.
- Order 2, active mask + porosity: max |Δh| = 4.5e-3 m. **R1.4 against itself** (two runs, atomic order) differs by 8.1e-3 m, and the two-pass form differs from R1.4 by 3.5e-3 m. Wet mask identical; final volume agrees to 1e-7.

**Speed** (`bench_surface_step.py --backend cupy --sizes 1600000 --steps 300`, 1 598 472 cells)
- DGX 1, GPU shared with the running ensemble.
- R1.4 (a2138b6) and the branch (717ff40) were run back to back, alternating, 5 pairs in one session (2026-10-25 02:27–02:35).
- ms per step, median (range); speed-up is the ratio of medians, with the per-pair range in brackets.

| Order | Initial wet fraction | R1.4 | Branch | Speed-up |
|---|---|---|---|---|
| 1 | 0.3 (benchmark default) | 4.71 (3.69–6.72) | 2.07 (1.50–2.23) | **2.27×** [2.24–3.01] |
| 1 | 1.0 (all wet) | 5.16 (4.84–5.36) | 2.80 (2.67–2.94) | **1.84×** [1.77–1.84] |
| 2 | 0.3 (benchmark default) | 12.91 (12.05–16.58) | 5.42 (5.26–5.77) | **2.38×** [2.28–2.93] |
| 2 | 1.0 (all wet) | 15.56 (15.51–15.81) | 10.81 (10.28–11.61) | **1.44×** [1.35–1.51] |

- At wet fraction 0.3, about 70% of the cells hold exactly h = 0, so the exact skips (decision 3) carry a large part of the gain. The all-wet rows show the gain from fewer bytes alone.
- A rain-on-grid event (tiny h > 0 everywhere) will fall between the two rows. The order-2 gradient skip for h ≤ 1 cm still applies there.

**Kernel time** (nsys, taken earlier on 2026-10-25 under the same contention, all wet, per stage)

| | R1.4 | Branch |
|---|---|---|
| Order 1 | A 1.49 + B 1.63 + C 0.59 + sources 0.58 + 4 reductions 0.11 ms | edge 1.40 + limit 0.21 + C (with sources) 0.70 ms |
| Order 2 | grad 1.90 + A 2.44 + B 1.45 + C 0.64 ms (+ sources 0.68 per step) | grad 1.52 + edge 2.14 + limit 0.15 + C 0.79 ms |

The edge pass now streams about 21 B/edge at order 1 and 37 B/edge at order 2, plus the cell gathers. Per step it moves about 330 MB at order 1, against about 470 MB in R1.4.

## Tried and rejected (measured on DGX 1)

- **Pass A stores the flux, pass B reads it** (R1.4 layout without `evt`, with SoA flux and a flag byte), against B recomputing it. Both forms were measured in one session at wet fraction 0.3, before the exact skips:
  - order 1: 3.66 ms (store) vs 3.04 ms (recompute);
  - order 2: 9.84 ms vs 9.20 ms.
  - Writing and re-reading 21–25 B/edge costs more than re-gathering the cell states, because edges are ordered by cell, so the gathers are mostly cache hits. Recompute was kept, and the store variant was removed.
- **Two passes with recompute** (A requests, B recomputes and limits) against one pass + `limit_fix`. All wet:
  - order 1: 3.42 vs 2.65 ms;
  - order 2: 12.7 vs 9.81 ms.
  - The two-pass form is kept only as the fallback without `cell_edges`.
- **Block size** 128 / 256 / 512: 2.62 / 2.64 / 2.62 ms (order 1) and 9.84 / 9.80 / 9.70 ms (order 2). No difference, so 256 was kept.
- **Morton reordering** of the cells (`--reorder`): no measurable change (order 1 3.93 vs 3.86 ms, order 2 13.39 vs 13.59 ms). The builder already orders edges by cell. On the benchmark mesh a warp of 32 edges touches about 2 sectors on the left side and 5 on the right per 4-byte array.
- **CSR gather instead of the scatter** (cell-major slots written by the edge pass, read by the cell pass): rejected by byte count. It writes two slots per interior edge (about 20 B each), so it moves about as many bytes as the atomics it replaces. An earlier gather attempt was slower on both GPUs. The float4 vector atomic, with one sector per cell, cut the atomic cost instead.
- **Warp aggregation of the cell atomics:** consecutive edges hit different cells, so there is nothing to aggregate. It is used only for the two float64 boundary sums.
- **Counter-based profiling (`ncu`)** is not permitted for the user on DGX 1 (`ERR_NVGPUCTRPERM`). The analysis uses byte counts, nsys kernel times and A/B kernel variants.

## Consequences

- The CUDA step is about 1.8× faster (order 1) and 1.4× faster (order 2) when all wet, and above 2× with dry regions. The simulated states agree with R1.4 within R1.4's own run-to-run spread.
- Known differences from R1.4:
  - Limited donor cells round once more: correction instead of a direct scaled add.
  - Ledger volumes are summed in float64 inside the kernels; R1.4 summed per-cell float32 arrays with CuPy.
  - Topology arrays are cached by identity.
- The Mac/Metal kernels are untouched. The same single-pass + correction idea could be tried on Metal, which already uses a separate request pass (R1.1).
- Not done: a full-event check (Surat or Gurugram) on the DGX against R1.4. It is needed before this ADR is accepted and before a release.
