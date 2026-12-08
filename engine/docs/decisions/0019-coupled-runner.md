# ADR-0019: Coupled run loop in the engine

- Status: proposed (2026-10-27, branch `feat/r1.6-lts`).
- Context: the coupled 1D-2D time loop (dt policy, forcing breaks, node inflows, maxima, timeline, mass ledger) lived in each case driver (Surat `run_case.py`, Navsari `speed/run_variant.py`). Engine options such as LTS changed what a driver must do (sub-step maxima, macro steps), and every driver had to follow. Navsari asked for the loop in the engine so that a case is configuration only.

## Decision

`floodastra.cases.run_coupled(system, surface, net, RunSchedule, RunOutputs)`:
- dt = min(dt_safety x `system.stable_dt`, max_dt), refreshed every `dt_refresh_steps` steps (the drivers' policy; with LTS `stable_dt` is the macro step);
- steps land on `breaks` (forcing changes) and on output times; piecewise-constant node inflows from `node_inflow_fn(t)`, re-evaluated per break segment;
- device maxima every step: depth (including `lts.step_max_depth_m`), node level, |link q|, summed q of named link groups;
- timeline every `output_interval_s`; optional callback;
- float64 host mass balance: surface + network (+ drain storage) change against rain on surface and nodes, 2D boundary and 1D fixed-level inflow, infiltration and drain outfall; `residual_over_throughput` with gross volumes moved.

Outputs to files (npz, summary json) stay with the case: their layout is case-specific.

## Evidence
`tests/analytic/test_coupled_runner.py`: equal to a hand-written loop bit for bit (NumPy); breaks honoured; ledger closure < 2e-5 of throughput with rain, infiltration, node inflow, bank exchange, global step and 3-level LTS, NumPy and MLX.
