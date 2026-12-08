# ADR-0006: Solvers for coastal-riverine cases, and engineering tolerances

- Status: proposed (2026-10-22)
- Context: Surat-type problems (a tidal river, creeks with irregular sections, wetlands, sewage-plant outfalls) are the first case needing all of these. They are general capabilities, not Surat code (ADR-0003).

## Solvers to write (in this order)

| # | Solver / component | Method | Why this method |
|---|---|---|---|
| S1 | 2D surface (exists) | HLL finite volume on triangles with hydrostatic reconstruction; fused CUDA and Metal kernels | Robust wetting/drying and shocks; now fast on both platforms |
| S2 | 2D fast mode (exists, to fuse) | Local inertial | 2–4× cheaper for slow floodplain storage; same coupler |
| S3 | Boundary forcing | Stage time series per edge set (tide); inflow hydrograph on an edge set (flux) or receiver cells; point sources Q(t); time-varying tailwater | The per-edge stage array is already supported by the fused kernels; add time interpolation on device |
| S4 | **1D open-channel network** | Explicit finite volume (HLL) on irregular sections via precomputed hydraulic tables (area, top width, wetted perimeter, conveyance vs stage); junctions by mass/stage compatibility; sub-cycling inside the 2D step | Fully on GPU on both platforms. MLX has no sparse linear solvers, so an implicit Preissmann scheme would need custom solvers. 1D cells of 20–50 m allow sub-steps of seconds, which is cheap. An implicit Preissmann option can be added later behind the same interface. |
| S5 | **1D–2D coupling** | Bank-edge lateral weir/orifice exchange along reaches (submerged and free); end connections; exchange computed once and applied to both sides (ADR on coupler) | Matches MIKE+ coupling semantics; conservative by construction |
| S6 | Structures | Weirs, flap and tide gates, sluices, culverts, pumps (rule-based) | Creek outfalls to the Tapi and tide-locked drainage |
| S7 | Losses | Infiltration (Horton, Green-Ampt; exists), evaporation | General |
| S8 | Groundwater (later) | Coupled storage/Darcy component with sub-cycling | Requested as part of the fully coupled system; the Gurugram DGX copy has a starting module |
| S9 | Diagnostics | Flux lines, class accounting, mass ledger | Validation and analysis |

## Engineering tolerances (speed with engineering-grade answers)

Targets are set by what matters for engineering decisions, not by machine precision.

| Item | Setting |
|---|---|
| Precision | float32 state everywhere; float64 only for mass ledgers and boundary volume sums |
| Fused-kernel vs reference twin | Logic exact (verified with FMA disabled); with FMA, relative difference ≤ 1e-4 |
| Mac vs DGX parity | Maximum depth difference ≤ 1 cm; depth RMSE ≤ 2 mm; wet-extent agreement (CSI) ≥ 0.99 at 5 cm; volume difference ≤ 0.1% |
| Mass balance per run | Residual ≤ 0.5% of total inflow volume |
| Time step | CFL 0.45–0.7 (HLL); 0.7–0.9 (local inertial); 1D sub-cycled at CFL ≤ 0.8 |
| Wet/dry threshold | 1–5 mm (case setting) |
| Outputs | Maxima at full resolution; snapshots every 5–15 min |
| Against MIKE+ (Surat) | Unchanged from the experiment plan: hard (signs, ranking, reversal, mass); soft (CSI ≥ 0.70, depth bias ≤ ±0.10 m, IRS within ±30%) |

Faster settings must stay inside these tolerances on the regression suite before becoming defaults.
