# ADR-0018: Semi-implicit 1D network solve

- Status: proposed (2026-10-27, branch `feat/r1.6-lts`); opt-in `network_solver="semi_implicit"`.
- Context: the explicit local-inertial network is limited by the gravity wave on its shortest links (Courant dt <= L / sqrt(g D)) and by node storage oscillation. Navsari: up to about 680 explicit sub-steps per surface step. Udit (27 Oct): replace explicit sub-stepping with an implicit or semi-implicit solve; keep the conservative bank exchange.

## Options considered

- **Preissmann four-point (MIKE 11 style)**: fully implicit Saint-Venant, second order with theta 0.5-0.6, very large steps; needs a block-tridiagonal / sparse nonsymmetric solve per Newton iteration with junction compatibility, and its well-known wet/dry and supercritical-flow difficulties (Froude > 1 at weirs and outfalls need special treatment). Large change to the network data model.
- **Semi-implicit local inertial (Casulli type)**: implicit head gradient, friction linearised, continuity with the node storage law. The system is a symmetric M-matrix (graph Laplacian) plus a monotone storage term: positive heads, unconditionally stable in the wave terms, solvable by Newton + PCG with no factorisation, matrix-free on the GPU. Same physics as the explicit scheme (local inertial with the engine's tables), so its results converge to the explicit ones as dt falls.
- Chosen: **semi-implicit local inertial**.

## Decisions

1. `physics/network_implicit.semi_implicit_step(arr, state, dt, ...)`: Q^{n+1} = c - d dH^{n+1}; c = (Q^n - dt advection) / D, d = g A dt / (L D), D = 1 + g dt |Q^n| A / K^2 (conveyance) or Manning; A, K at the time-n face level. Node continuity V(H^{n+1}) + dt sum d (H_i - H_j)^{n+1} = V(H^n) + dt (c terms + q).
2. Newton on V(H) (Jacobian diag(dV/dH) + dt L_d), each step solved by Jacobi-PCG (matrix-free, plain `xp`). Fixed-level nodes are Dirichlet.
3. **Exact conservation**: after the solve, flows are formed from the heads, donor-limited, and the node volumes are updated explicitly from them; the volume balance does not depend on the solver tolerance.
4. **Structures** (weirs, flap weirs/gates, culverts, pumps) keep their explicit discharge law at time-n heads (d = 0 on those links); flap gates stay one-way. Advection is explicit (in c).
5. Positivity: the explicit part c is outflow-limited per node; heads are not allowed below the node bed.
6. `CoupledChannelSurface(network_solver="semi_implicit", network_dt_max_s=1.0)`: ceil(dt / network_dt_max) solves per surface step; the bank exchange is unchanged.

## Evidence

- `tests/analytic/test_network_implicit.py`: still water; tidal creek with a 0.3 m stub link (explicit Courant step 0.05 s) against the explicit scheme at 1 s: max level difference <= 2 cm at dt 1 s, <= 4 cm at 5 s, <= 25 cm at 30 s (600x the explicit limit, still stable); volume balance to 1e-5 relative (measured mm3 on 20,000 m3); structures and drying without negative volume.
- Coupled ledger closure with the semi-implicit network (global step and 3-level LTS), NumPy and MLX.

## Consequences and open items

- First order in time in the wave terms (backward Euler): it damps tides slightly; use dt <= 1 s for tidal creek accuracy at the cm level (tested), larger steps for drainage networks.
- Not yet fused: the PCG reduces with host syncs per iteration (fine on NumPy / CuPy, slow on MLX). A single-threadgroup fused Newton-PCG kernel (as ADR-0016) is the next step before it can replace the explicit path on the Mac.
- Not yet validated on Surat creeks against the explicit solver over a full event.
