# ADR-0008: Infiltration with finite soil storage

- Status: accepted (2026-10-24)
- Context: R1.0 has one infiltration path, `TriangularSurfaceForcing.infiltration_capacity_mps`. It is a stateless capacity with no storage limit, and the coupled driver (`CoupledChannelSurface`) never sets it. Cases with pervious land cover need a loss that decays as the soil wets, stops when the soil store is full, varies by land-cover class, and appears in the volume ledger.

## Decisions

1. **A separate operator, applied after sources.** `physics/soil_infiltration.py` (`SoilInfiltration`) is called once per 2D step, after `step_triangular_surface` has added rainfall and sources.
   - It uses plain `xp` operations (NumPy, CuPy, MLX). There is no new fused kernel, and the fused source kernels are unchanged.
   - It is configured with `InfiltrationParams`, passed as `CoupledChannelSurface(..., infiltration=...)`. The default `None` skips the operator.
2. **Horton in cumulative-infiltration form.** Per cell, with parameters f_0, f_c [m/s], k [1/s] and S_max [m]:
   - Fcap(t) = f_c t + D (1 − e^(−k t)), with D = (f_0 − f_c)/k.
   - The state is F (cumulative infiltration). The equivalent ponding time t_p satisfies Fcap(t_p) = F, so the capacity depends on F and not on clock time.
   - The step potential is the exact ponded increment P = f_c dt + D e^(−k t_p)(1 − e^(−k dt)), evaluated with `expm1`.
   - The step loss is I = min(h, P, max(S_max − F, 0)). Then h ← h − I and F ← F + I.
   - t_p advances by dt when I = P. Otherwise it advances by the Newton step I / f(t_p). One further Newton correction is applied at the start of each step. Fcap is concave, so the iterates stay at or below the root.
   - The cost is two exponentials per cell per step, with no iteration loop.
3. **State arrays.** Per cell: `cumulative_m` (F), `equivalent_time_s` (t_p) and `roundoff_m`. `roundoff_m` is a compensated-summation carry, so float32 F does not drift over 10⁵ small increments.
   - `initial_storage_fraction` sets F(0) = fraction × S_max. The initial t_p is solved on the host in float64.
4. **Areas and momentum.** Rates, F and S_max refer to the cell storage area (cell area × porosity).
   - The step volume is Σ I·A_s. It accumulates in ledger entry `infiltration_m3`, which is present only when the operator is on.
   - hu and hv are scaled by h_new/h_old where loss occurs, and set to zero where the cell becomes dry.
   - Cells with no loss in a step, including every cell with S_max = 0, are returned bit for bit.
5. **Per-cell parameters.** Every parameter is a scalar or one value per cell. `InfiltrationParams.from_classes(codes, {code: (f_0, f_c, k, S_max)})` maps land-cover codes to cells. Codes missing from the table get zero parameters.
6. **The legacy path is unchanged.** `core/infiltration.py`, `InfiltrationConfig` and `infiltration_capacity_mps` are kept as they were.

## Evidence

- **Off-path identity:** a coupled 1D–2D NumPy run (400 steps, rain, bank exchange) gives the same SHA-256 of h, hu, hv, 1D volume and 1D discharge, and the same ledger, on R1.0 and on this branch.
  - With S_max = 0 everywhere, the result equals the off run bit for bit on NumPy.
  - On MLX and CUDA the flux kernels use atomics and are not bit-reproducible run to run. There, an operator-level test checks that cells without loss are returned bit for bit.
- **Analytic, ponded column:**
  - Operator alone in float64, dt = 0.5, 7 and 300 s: F matches min(Fcap(t), S_max) to a relative 1e-12, and F stops at S_max.
  - Flat closed basin through `step_triangular_surface` in float32, on NumPy and MLX: F matches to a relative 2e-6 over 4 h. Final h = h_0 − S_max to 1e-5.
- **Time-step independence:** with intermittent rain below and above capacity and dry spells, F and h at 3 h agree to a relative 1e-9 for dt = 1, 10 and 60 s.
- **Mass balance:** in a coupled run with three land-cover classes (one with S_max = 0), rain and initial storage, surface + 1D volume + `infiltration_m3` equals initial + sources to a relative 6.4e-6. The same run without infiltration closes to 5.7e-6, which is float32 round-off of the existing step. Σ(F − F_0)·A equals the ledger to 1e-5.
- **Cost** (`benchmarks/bench_surface_step.py --infiltration`, 1 M cells, order 1, per-cell parameters):
  - NumPy: +12–16 ms on 138–141 ms per step (about 10 %).
  - MLX: +1.0–1.3 ms on 1.3–1.6 ms per step. These figures were taken with the Mac GPU shared with another run.
  - An `mx.compile` of the same function measured about half the MLX cost. It is not used, to keep a single `xp` code path.
  - CUDA has not been measured.

## Consequences

- Cases enable infiltration by passing `InfiltrationParams`. Results without it are unchanged.
- Drivers other than `CoupledChannelSurface` call `SoilInfiltration.apply` after each surface step and add the returned volume to their own balance.
- On GPU the operator costs about as much as an order-1 surface step at 1 M cells. A fused or compiled form is the option if that cost matters.
- The engine has no checkpoint format. A driver that restarts a run must save the three state arrays.
