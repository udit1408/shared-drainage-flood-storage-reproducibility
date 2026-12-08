# FloodAstra+ production status

- Updated: 2026-10-23 (afternoon: ADR-0007)
- Release: **R1.0** (package 1.0.0); see `RELEASES.md`

## What is production-ready

| Capability | Status | Evidence |
|---|---|---|
| 2D shallow-water solver on unstructured triangles (HLL, hydrostatic reconstruction, wetting/drying, Manning by cell) | ✅ | Legacy test suite (115) + fused-kernel twin tests across 10 feature combinations |
| 2D second order (MUSCL level/velocity + limiter, Heun), opt-in `spatial_order=2` (ADR-0007) | ✅ | Lake at rest kept; dam-break L1 error 3.3× lower; twin tests at order 1 and 2 |
| Characteristic (Riemann-invariant) stage boundary `riemann` (ADR-0007) | ✅ | Twin tests; Surat hour-1 tidal inflow within 5 % of MIKE+ |
| Semi-implicit bank exchange `implicit` (ADR-0007) | ✅ | Conservative, never overshoots; twin and analytic tests |
| Fused GPU kernels: macOS (Metal/MLX) and NVIDIA (CUDA/CuPy), identical logic | ✅ | Twin tests; with FMA disabled, results match the reference to 1e-6 |
| Mac ↔ DGX parity | ✅ | Surat S3 first hour: identical step count, ledger volumes within 0.01 % |
| Boundaries: tide/stage series per edge set, inflow hydrographs, point sources, outflow, reflective/closed | ✅ | Analytic tests (tide fill + mass closure, inflow and source volumes) |
| 1D open-channel network on irregular sections (node-link, local inertial, semi-implicit friction) | ✅ (see limitations) | Still water, Manning normal depth (2 %), junction mass, tidal channel |
| Hydraulic structures (weir, flap weir, gate, tide gate, culvert, pump) | ✅ | Discharge laws, tide gate behaviour, pump volume/stop |
| Conservative 1D–2D bank coupling (weir + submergence; identical volumes both sides; fused kernels) | ✅ | Total water conserved to 1e-5 in tests |
| Rain / infiltration / evaporation sources (fused) | ✅ | Twin tests |
| General accounting (class maps, net/gross scenario differences, polygon budgets) | ✅ | Reproduces 16/16 published Surat Fig. 3/4 values from MIKE+ rasters |
| MIKE+ importers (.mesh, lateral links; dfs/res1d/xns11 via container exports) | ✅ | Surat case built from the shared MIKE+ files |
| Mesh cleanup (sliver collapse) and vectorised topology build | ✅ | Surat: 0.06 % of cells, area kept to 4e-6, dt ×10; 4M-triangle topology 0.8 s |

## Validation against MIKE+ (Surat, case `surat-R1.0`, element by element)

R1.0 (B, S2 and S3, 14 h event):

| Metric | B | S2 | S3 | Tolerance |
|---|---|---|---|---|
| CSI (max depth >= 0.05 m) | 0.925 | 0.934 | 0.937 | >= 0.70 |
| Max-depth bias | -0.030 m | -0.009 m | -0.008 m | +/-0.10 m |
| Max-depth MAE | 0.097 m | 0.089 m | 0.089 m | reported |
| 1D level MAE at end | n/a | 0.18 m | 0.18 m | <= 0.30 m (Creek5 0.33-0.38) |
| Mac vs DGX (S2) | | max diff 0.65 mm, RMSE 0.006 mm | | <= 1 cm |

IRS: signs, ranking and the S2 -> S3 reversal agree with MIKE+. Magnitudes: 6 of 16 are within +/-30 %; the small quantities (donor relief, S3 net/gross non-designated) fall within the two-model range.

Earlier development validation (pre-R1.0):

S3 scenario, 14 h event, Mac (Metal):

| Metric | Result | Tolerance |
|---|---|---|
| CSI (max depth ≥ 0.05 m) | 0.917 | ≥ 0.70 |
| Hit rate / false-alarm ratio | 0.94 / 0.02 | — |
| Max-depth bias (cells wet in both) | −0.088 m | ±0.10 m |
| Max-depth MAE / share within 0.10 m | 0.16 m / 79 % | reported |
| Hourly 2D volume | 0–3 % (h2–h11), −2 % at peak; −4 to −6 % in late recession; +17 % in hour 1 | reported |
| 1D levels at end: Tapi / creeks MAE | 0.15 m / 0.3–1.1 m | ≤ 0.30 m (creeks exceed) |
| Wall time, 14 h event, 1.66 M cells + 867-node network | Mac 15.4 min; DGX ~11 min (5.6 ms/step) | — |

## Known limitations (open)

1. **1D creek levels:** v5 end-of-event MAE is 0.23 m against MIKE+ (Tapi 0.20, creeks 0.11–0.52 m). The 1D model is explicit local inertial, while MIKE+ is implicit fully dynamic.
2. **Early bank spill on Surat's Branch:** about 2× MIKE+ in hour 1 (11.8 vs 6.1 M m³ net), with Branch levels matching to 0.04 m.
   - Ruled out: crest rule (MIKE+ 'Highest' is now reproduced), implicit vs explicit exchange, initial discharge.
   - Not tuned. A sensitivity on the bank weir coefficient is planned.
3. 1D network kernels are not yet fused. The DGX coupled step is 5.6 ms vs a 4 ms 2D step.
4. Groundwater component (S8) not yet implemented.
5. Gridded rainfall and flux-line outputs not yet implemented (polygon budgets are available).

## Running in production

- **Install:** `pip install -e ".[mlx]"` on macOS, or `".[cuda]"` on DGX (Python 3.12).
- **Tests:** `pytest` (Mac); on DGX, `pytest --mlx-via-cupy`. Both must be green before a release.
- **Cases** live in project repositories (ADR-0003) and pin a FloodAstra+ tag.
- **Each run** writes maxima, hourly snapshots, the mass ledger and a summary with timings.
- **Remote:** the private git remote is on DGX spark-6ab9 (`ci-host:$PROJECT/git/FloodAstraPlus.git`).
