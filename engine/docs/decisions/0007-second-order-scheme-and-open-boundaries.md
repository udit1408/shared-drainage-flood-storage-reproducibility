# ADR-0007: Second-order 2D scheme, characteristic stage boundaries, semi-implicit bank exchange

- Status: accepted (2026-10-23)
- Context: In the Surat validation, the first-order 2D scheme let 15 % less tidal water in during the first hour than MIKE 21 FM (34.7 vs 40.8 M m³). The MIKE 21 FM setup runs higher order in space and time.

## Decisions

1. **Spatial order is a topology setting** (`spatial_order`: 1 or 2).
   - Order 2 has these components:
     - MUSCL reconstruction of water level, u and v at edge midpoints.
     - Green-Gauss cell gradients over faces whose neighbours are both wet (dry neighbours act as walls).
     - A per-edge minmod limiter against the neighbour jump.
     - A bed that stays piecewise constant per cell, so hydrostatic reconstruction stays well balanced.
     - Heun (SSP-RK2) time stepping.
   - First order is kept:
     - for edges of cells touching the domain boundary (`edge_second_order`);
     - for cells shallower than `MUSCL_WET_DEPTH_M` (0.01 m).
   - All passes are fused on CUDA and Metal, with an atomic-free gather for the gradients.
   - The Heun average is formed inside the second stage's cell pass.
2. **Stage boundaries have three ghost-velocity treatments** (`STAGE_BOUNDARY_VELOCITY`):
   - `zero`: legacy;
   - `extrapolate`;
   - `riemann`: the normal velocity comes from the outgoing invariant u_n + 2c at the prescribed level, and the tangential velocity is upwinded.
   - Use `riemann` with order 2. On Surat, `extrapolate` fed back at the tidal edge under order 2 (20–60 m/s within 30 s).
3. **Bank exchange has two schemes** (`exchange_scheme`):
   - `explicit`: clipped at the level-equalisation volume V_eq;
   - `implicit`: Q dt / (1 + |Q dt| / V_eq), a local semi-implicit form with no global solve and no measurable cost.
4. **Engine defaults are unchanged**: order 1, `extrapolate`, `explicit`. That keeps every earlier result reproducible.
   - Cases choose the configuration. The recommended production configuration for tidal and coastal-riverine cases is order 2 + `riemann` + `implicit`.
   - Order 1 remains the fast screening mode.

## Evidence

- **Analytic:**
  - Lake at rest with emergent bumps is preserved (≤ 1e-4 m).
  - Wet dam break: L1 error is 3.3× lower than order 1.
  - A wetting front on a dry slope stays positive and conservative (≤ 1e-5).
- **Twin tests:** fused CUDA and Metal match the reference at order 1 and 2 for every boundary type, active masks, porosity, barriers and round-off compensation, both with and without sources. The input state is never modified.
- **Surat S3, hour 1:**
  - Sea-boundary inflow is 42.8 M m³ against MIKE+'s 40.8 (order 1: 34.7).
  - Hour 2 is within 2 %.
- **Cost:** an order-2 step costs about 2.3–2.5× an order-1 step on 1.6 M cells (Mac 4.9 ms; DGX 12.4 ms with the GPU shared).

## Consequences

- An order-2 Surat event takes about 50 min on the Mac (about 3.5 min per simulated hour early in the event; slower at peak flows).
- Gather variants of the flux scatter were tried and were slower on both GPUs (DGX 16.0 vs 12.4 ms), so the edge scatter keeps atomics.
