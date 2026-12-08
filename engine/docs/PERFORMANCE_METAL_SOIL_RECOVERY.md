# Opt-in Metal soil recovery fusion

Research candidate based on `46ef3d3`. This combines the existing storage-driven soil recovery arithmetic in one Metal kernel. It changes neither the infiltration/drainage law nor the global CFL timestep. Existing running validations retain their pinned source.

Enable only on a validated candidate snapshot with `FLOODASTRA_METAL_SOIL_RECOVERY=1`; the default remains the array implementation. The CUDA implementation is unchanged. Real MLX float32 arrays are required. The test-only CuPy shim, explicit reference mode, empty inputs and non-float32 arrays stay on the reference path.

The kernel retains the same eight Newton iterations, exact operation ordering, compensated retained-storage update and separate drained-volume reduction. It uses the MLX float32 expm1 implementation, whose copyright and redistribution notice are retained in the module. Floating-point contraction is disabled before the helper; explicit FMA inside MLX's expm1 approximation is retained. Scalar cumulative infiltration and deep-percolation ledgers continue through the existing compensated `_add_flux` method.

## Measured feature gates

- Four 1031-cell fixtures, each 12 consecutive steps at dt 0.001, 0.024, 5 and 3600 seconds: all returned physical fields and all soil/flux states match the existing array path bitwise, zero ULP. Cases include zero capacity, constant infiltration capacity and closed lower boundaries.
- Twenty CPU regression/dispatch checks pass, including default-off, explicit reference, non-float32, empty arrays and the CuPy-backed MLX stand-in.
- Full wet Gurugram chain, 799303 cells, preserved complete h/hu/hv/drain state, newly prepared August24 soil parameters, test forcing clock restarted. This is a component/integrated performance diagnostic, not a continuation or observation validation.
- ABBA, 500 steps per arm, first100 excluded, synchronized timings after the review fix: array4.398ms/step, native3.069ms/step. Ratio0.6978, approximately30.2% less compute time (1.43x throughput). Timesteps remain the same within unchanged atomic run-to-run variation.
- Maximum native/reference depth differences over the matched run: 0.0138–0.0159mm. The unchanged-reference repeat maximum is0.0148mm. Whole-step bitwise determinism is not claimed: the surface flux accumulation uses unchanged atomics.
- Independent initial-state-aware surface/drain mass residuals: approximately -0.85 to -0.87m3 on8.35millionm3 initial storage (about1.0e-7 relative). The driver cold-start residual ratio is invalid for this deliberately wet restart and is not used as evidence. Soil flux/storage balances are recorded separately.

Receipts and reproducible harnesses are under `$PROJECT/bridge/night_20261101/timestep_review/` and `gurugram_paper/metal_0824_fused_recovery_speed_v2.json`.

## Qualification

The complete Mac suite with this option enabled passed:604passed,9skipped,775seconds,sourceunchanged. A prior attempt found a marginal failure in the unchanged compensated-coupling fixture (which does not call this operator); three baseline and three candidate repetitions all passed the unchanged ceiling, followed by this clean complete suite. Both attempts are retained.

Given-input recovery parity was also checked at20evolved calls within500full-chain steps:15,986,060cell cases, all four outputs bitwise0ULP.

Claude approved explicit opt-in Mac-only research use after the clean full Mac gate, on its own branch with defaultOFF. The CUDA path is unchanged and the stand-in guard is CPU-tested. A full CUDA regression gate and final peer review are required before any release/tag or cited paper engine. No existing release is amended. This speedup does not resolve the separate question of the current paper events' small CFL timestep, and no proportional whole-event saving is assumed without an event measurement.
