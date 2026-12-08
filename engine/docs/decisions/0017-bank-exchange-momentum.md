# ADR-0017: Bank-exchange capture removes its share of 2D momentum

- Status: proposed (2026-10-27, R1.6 branch `feat/r1.6-lts`)
- Context: `CoupledChannelSurface.step` (R1.2 to R1.5) applied the per-pair 1D-2D exchange volumes to the 2D depth and passed `hu`, `hv` through unchanged. When the 1D network captures water from a cell, the cell loses mass but keeps its momentum, so u = hu / h grows. Found on Navsari (`claude_design/floodastra_plus/D015_COMPARISON.md`): a 1.24 m² low-porosity bank cell (cell 849298) held at 0.74 m depth reached 5.9-12 m/s and set the global time step (0.0073 s, 0.0008 s in another run). With the exchange off the same cell fills to 1.38 m and slows to 2.7 m/s.
- The fused coupling kernels (`kernels/coupling_kernels.py`) only compute the pair volumes; the state update is the one array expression in the driver, so one fix covers NumPy, MLX and CUDA.

## Decision

1. `CoupledChannelSurface(exchange_momentum="scale")`, the new default, in `apply_exchange`:
   - **capture** (net cell change < 0): hu, hv are multiplied by h_new / h_old. The removed water takes its share of the momentum; the velocity of the remaining water is unchanged. This is the rule the engine already uses for infiltration (ADR-0008), drain inlets (ADR-0010) and the vertical losses in `_apply_sources`, and the rule of the old FloodAstra engine.
   - **release** (net change > 0): mass is added with zero 2D momentum (the velocity of the cell falls). The 1D link's lateral momentum is not transferred: the bank exchange is a weir law normal to the bank, the 1D discharge runs along the channel, and a weir jet's momentum is dissipated in the stilling of the overtopping flow over a 2D cell. Zero momentum is the conservative (dissipative) choice.
   - Capture cells left with h_new <= min depth (1e-5 m) get zero momentum (the rule is applied on capture only; release cells keep their hu, hv and gain water with none).
2. `exchange_momentum="legacy"` keeps the R1.2-R1.5 behaviour for reproducing earlier runs.
3. Other places that remove 2D water were checked: soil infiltration (`physics/soil_infiltration.py`, reference and fused kernel) and drain capture (`physics/drain_network.py`, ADR-0010) already scale momentum by h_new / h_old; `_apply_sources` scales for infiltration capacity and evaporation; rain adds mass without momentum. No change there.
4. The exchange update uses the local time stepper's compensated carry when LTS is on (ADR-0014).

## Consequences

- **Results change** wherever the bank exchange captures water from moving cells: this is a minor-release item only with a re-validation (R1.6), not a patch. It also affects the Surat IRS runs (R1.2 baseline): the R1.2 creek spill, exchange volumes and maxima must be re-checked with the fix (`examples/surat/run_case_lts.py --exchange-momentum scale|legacy`), before the paper baseline is decided.
- Tests: `tests/analytic/test_channel_surface_coupling.py::test_bank_capture_removes_its_share_of_momentum` (velocity unchanged on capture, momentum share removed, legacy velocity grows) and `::test_cell_draining_through_the_bank_keeps_a_bounded_velocity` (20 min of floodplain draining into a low channel), on NumPy, MLX and CUDA.

## Evidence

Navsari saved state `build_zeroBC/diag_dt_collapse_state.npz` (830.78 min, read only; script `examples/navsari/check_exchange_momentum.py`), coupled global steps, dt refreshed every 10 steps:

| | cell 849298 at step 100 / 300 / 600 (h m, u m/s) | global dt (s) |
|---|---|---|
| legacy (R1.5) | 0.742, 5.98 / 0.746, 6.08 / 0.753, 6.22 | 0.00795 → 0.00772 (falling) |
| scale (this ADR) | 0.732, 2.96 / 0.707, 0.99 / 0.838, 0.68 | 0.00899, steady: now set by the porosity-limited cells (L_hyd 0.06 m), not by a jet |
| scale + multi-level LTS (ADR-0014) | 1.571, 0.03 (step 100) / 1.856, 0.03 (step 300) | macro step 0.58 s; residual / throughput -3.0e-6 over 173 s |

The global float32 path still has the known rounding drift in deep tidal cells (residual / throughput 0.006-0.024 over 5 s with either mode); the compensated LTS path removes most of it (ADR-0014).
