# ADR-0010: Storm-drain network coupled to the 2D surface

- Status: accepted (2026-10-24)
- Context: The Gurugram case needs its storm drains and trunk legs (about 37 500 links, 30 300 nodes, 4 outfalls). R1.3 has pipe physics copied from `gpu_flood` (`core/drainage.py`, `core/pipe_kernels.py`, `step_triangular_dynamic_pipe_network`), but `CoupledChannelSurface` never calls it. It couples the 2D surface only to the 1D open-channel network. The copied stepper also has gaps for this case:
  - no sub-stepping;
  - outfalls are orifices, with no fixed-head boundary and no flap gate;
  - capture and backflow have no level-equalisation limit;
  - it is not part of the coupled ledger.
- Scope of stage 1: storm drains, trunk legs and inlets. The sewer network is excluded.

## Decisions

1. **A new operator in `physics/drain_network.py`, called from the coupled driver.**
   - `CoupledChannelSurface(..., drain_network=DrainNetworkSpec(...))`. The default `None` adds no work, and the code path is the R1.3 path.
   - The driver builds a `DrainNetwork` (`system.drain`). Each 2D step it runs the drain network after infiltration and before the 1D sub-steps, in `n` equal sub-steps.
   - The network state lives in the operator: `node_volume_m3` and `link_flow_m3ps`. `step(surface, net, t, dt)` keeps its signature.
   - Other drivers call `DrainNetwork.step(h, hu, hv, t, dt)` directly.
   - It uses plain `xp` operations (NumPy, CuPy, MLX). On MLX the sub-step is one `mx.compile` function (`compile_mlx=True`). It is a pure function of (h, hu, hv, node volume, link flow, accumulators, outfall heads, dt).
   - The copied `gpu_flood` functions stay as they were. The new module reuses `saint_venant_link_flow_update`, the conduit geometry functions and the donor limiters.
2. **Node-storage model.**
   - Water is stored at nodes with plan area `node_storage_area_m2`. Head = invert + V / A_node. Links store nothing.
   - `link_storage_to_nodes=True` adds half of each link's plan area (length × diameter or width) to both end nodes. `min_node_storage_area_m2` floors the node areas. Both are off by default, so the areas given are used as they are.
3. **Sub-step order:**
   1. inlet exchange;
   2. link momentum and continuity;
   3. outfalls;
   4. surcharge return.

   The surface depth is changed only on the cells the network touches (inlet and surcharge cells). Other cells are returned bit for bit.
4. **Inlets: weir–orifice by head.** With dH = z_b + h − H_node:
   - capture (dH > 0): Q = min(C_o A_o √(2g dH), C_w P h √(2g h));
   - backflow (dH < 0): Q = −C_o A_o √(2g |dH|).
   - Defaults: A_o = 0.15 m², C_o = 0.62, C_w = 0.45. P defaults to the perimeter of a circle of area A_o. Every inlet parameter can also be one value per inlet.
   - |Q dt| is limited by the level-equalisation volume |dH| a_s a_n / (a_s + a_n). Here a_s and a_n are the inlet's shares of the cell and node storage areas.
   - |Q dt| is then limited by the donor volume. Requests on one cell or one node are scaled together.
   - Where water is captured, hu and hv are scaled by h_new / h_old.
5. **Links: local inertial with implicit friction.** Q ← (Q + g A dt ΔH / L) / (1 + dt (g n² |Q| / (R^{4/3} A) + K |Q| / (2 L A))).
   - The end heads are max(node head, link end invert).
   - A and R are taken at the mean of the two end depths, by geometry code:
     - 1: circular, with a Preissmann slot above the crown (pressurised; wave speed 30 m/s);
     - 2: open rectangular, capped at the bank height;
     - 3: closed rectangular, with a slot.
   - Flow is set to zero out of a dry link end and where the mean depth is below `min_flow_depth_m` (1e-4 m).
   - `link_capacity_m3ps` caps |Q| when it is given.
   - Transfers Q dt are limited by the donor node volume.
   - End inverts come from `link_from_invert_m` / `link_to_invert_m`, else `link_invert_m` for both ends, else the node inverts.
6. **Outfalls are fixed-head nodes.**
   - Head = max(tailwater, node invert). A NaN or missing tailwater is a free outfall, with the head at the invert.
   - `outfall_head_m` takes a dict {node: head}, one value per outfall node, or one value per node. `outfall_head_fn(t)` sets the heads in time.
   - Outfall storage is unbounded. The net volume that links deliver to an outfall node in a sub-step is the outfall discharge. That node's volume is then reset to 0.
   - With `outfall_flap_gate=True` (the default), flow from the outfall into the network is set to zero. With False, a tailwater above the network fills it (backflow).
7. **Surcharge.** Node volume above A_node × (rim − invert) is returned to `node_cell`. A node with `node_cell < 0` keeps it, with its head above the rim (a sealed node).
8. **Stable sub-step.** dt_d = cfl × 2 / ω_max, with cfl = 0.5.
   - ω_max² ≤ max over nodes of 2 g Σ(A_full / L) / A_node. This is the Gershgorin bound of the node–link gravity oscillation, which is the only explicit part of the update.
   - It uses full-bore areas, so it depends on geometry only and is computed once.
   - `n = ceil(dt_2D / dt_d)`. `max_substeps` can cap n.
9. **Ledger.** Present only when the network is on:
   - `drain_capture_m3`: surface → drains;
   - `drain_return_m3`: inlet backflow + rim surcharge;
   - `drain_outfall_m3`: net out at outfalls;
   - `drain_storage_m3`: current Σ node volume;
   - `drain_initial_storage_m3`.

   Closure: surface + 1D + `drain_storage_m3` + `drain_outfall_m3` + `infiltration_m3` = initial (including `drain_initial_storage_m3`) + sources + boundary terms.

   Per element, the operator also keeps `node_overflow_m3` (cumulative rim surcharge) and `outfall_volume_m3` (one value per outfall node).
10. **Case input.** `DrainNetworkSpec.from_arrays(mapping, inlet_mask=..., **options)` reads the field names directly, for example from an `np.load` of the case `.npz`, and ignores other keys.
    - Inlets default to every non-outfall node at its `node_cell`.
    - Inlets at outfall nodes, and inlets with a negative cell, are dropped.

## Evidence

- **Off-path identity:**
  - A coupled NumPy run (rain, bank exchange, infiltration, 400 steps) gives the same SHA-256 of h, hu, hv, 1D volume and 1D discharge, and the same ledger, on R1.3 and on this branch. This holds with `drain_network` omitted and with `drain_network=None`.
  - `test_drain_off_and_inactive_network_leave_the_coupled_run_unchanged` checks a network with zero inlet area and no surcharge against the off run. The states are bit-identical on NumPy, and the drain ledger entries are 0.
- **Inlet, weir regime** (one cell of 10⁴ m², h_0 = 0.05 m, P = 1.5 m, 3000 s; the analytic result is h = (h_0^{-1/2} + k t / 2A)^{-2}):

  | Backend | First-step rate, rel. error | h(3000 s), rel. error | Mass, rel. error |
  |---|---|---|---|
  | NumPy float64 | 0 | −2.9e-6 | 4e-15 |
  | MLX float32 | 8e-8 | −4.0e-6 | 3.5e-7 |

- **Inlet, orifice regime** (h_0 = 1 m, 10 m above the node invert, P = 50 m; the analytic result is √(h + Δz) = √(h_0 + Δz) − c t / 2A, with the node head taken at the invert):
  - first-step rate: rel. error 2e-16 (NumPy), 3e-8 (MLX);
  - drawdown at 3000 s: −1.6e-5 (NumPy), −1.2e-5 (MLX). The difference is the node depth above the invert while the pipe runs.
- **Full-bore surcharge** (reservoir cell → sealed node → 0.3 m pipe, 100 m long → dead-end node in a hollow; 600 s):
  - The pipe runs pressurised: heads 11.30 m and 5.00 m against crowns 8.30 m and 3.30 m.
  - The downstream node is held at its rim.
  - Q = 0.2490 m³/s. Manning full bore with the model's slot area gives a relative difference of 4e-10 (NumPy) and −1.6e-7 (MLX).
  - The rate returned to the surface equals Q to 8e-16 (NumPy) and 1.8e-7 (MLX).
  - Surface + node storage are conserved.
- **Flap gate and tailwater:** a tailwater 1 m above the node invert fills the network only without the flap gate. Inflow from the outfall equals the stored volume.
- **Coupled mass balance** (400-cell mesh, 1D channel, bank exchange, rain 60 mm/h, infiltration, 9-node drain chain with one 0.3 m pipe that surcharges, free outfall, 1200 s, 3 drain sub-steps per 2D step):
  - closure to a relative 5.6e-7 (NumPy) and 5.5e-7 (MLX);
  - capture 1157 m³, return 622 m³, outfall 526 m³.
- **Gurugram network** (`storm_trunk_network.npz`: 30 297 nodes, 37 538 links, all of code 2, 30 293 inlets):
  - The stable sub-step is 0.016 s with the given node areas. 52 nodes have the 0.01 m² floor.
  - It is 0.052 s with `min_node_storage_area_m2=0.1`, 0.164 s with 1.0, and 0.725 s with `link_storage_to_nodes=True`.
- **Cost** (`benchmarks/bench_coupled.py --drain-links 30000`, 1 M cells, order 1, synthetic tree with 30 000 links and 30 000 inlets, one sub-step per 0.5 s step):
  - NumPy: 147.9–149.1 ms per step with drains, 145.3–148.4 ms without. The difference is within run-to-run spread.
  - MLX: 3.60–3.75 ms with drains, 3.19–3.31 ms without (+0.3 to +0.5 ms per sub-step).
  - Before `mx.compile`, the same MLX code measured +0.9 to +1.4 ms.
  - Drain operator alone (`benchmarks/bench_drain_network.py`, with a host sync every sub-step):
    - NumPy: 3.9–4.1 ms per sub-step (synthetic) and 4.1 ms (Gurugram network, 0.8 M cells).
    - MLX: 1.25–1.30 ms per sub-step.
  - The MLX figures were taken with the Mac GPU shared with another run. CUDA has not been measured.

## Consequences

- Cases enable the network by passing `DrainNetworkSpec`. Results without it are unchanged.
- The cost per 2D step is the per-sub-step cost × n. With the Gurugram areas as given, n is about 30–60 for a 0.5–1 s surface step. The stability limit comes from the 0.01 m² nodes.
  - The case chooses how node storage is represented: link plan area, a floor, or corrected node areas. That choice decides n.
  - `link_storage_to_nodes=True` double-counts storage if the node areas already include conduit shares.
- `link_capacity_m3ps`, when present in the case arrays, caps |Q|. Pass `link_capacity_m3ps=None` to `from_arrays` to use friction alone.
- Not in stage 1:
  - outfalls into the 1D channel network (tailwater from a 1D node level, and the volume added to that node);
  - weighted surcharge return to several cells;
  - CUDA timing;
  - a fused kernel.
- The engine has no checkpoint format. A driver that restarts a run must save `DrainNetwork.device_arrays()`, which holds node volume, link flow, node overflow and outfall volumes.
