# ADR-0009: Flux lines and exchange groups (control-section accounting)

- Status: accepted (2026-10-24)
- Context: Experiment E7 asks whether water leaving donor and built-up areas reaches the designated wetland. The R1.2 ledger has domain totals only: `exchange_1d_to_2d_m3`, `surface_boundary_net_m3` and the source terms. A case needs two more things:
  - the volume crossing named sections of the 2D mesh, net and in each direction;
  - the bank exchange per reach.
- These are outputs only. The simulated state (h, hu, hv, 1D volume and discharge) must be the same with the accounting on or off, and no default changes.

## Decisions

1. **Edge transfers, not cell-group budgets.** The line volume is summed from the per-edge transfer that the surface step applies to the cells.
   - A cell-group budget (Δ volume − sources − exchange − boundary flux) gives only the net outflow of the whole group. It cannot give gross volumes in each direction, and it cannot give a section that is only part of a group's boundary. It also depends on per-cell source and loss terms that the fused source kernel does not return.
   - The edge transfer is the donor-limited value `lf · scale · w · dt`:
     - `lf` is the HLL mass flux.
     - `scale` is the donor-volume limit of edge pass B.
     - `w` is the edge length × open fraction.
   - For order 2 the line uses the Heun average 0.5 (V₁ + V₂) of the two stages. This matches the update h₀ + ½ dt (Δ₁ + Δ₂) that the fused cell pass forms.
2. **Probe edges in the surface step.** `step_triangular_surface(..., probe_edges=None)` is a new keyword argument. With an int array of edge ids, `TriangularSurfaceDiagnostics.probe_edge_volume_m3` (a new field, default None) holds the transfer at those edges. It is positive along the stored edge normal: left → right, or outward on boundary edges.
   - NumPy reference: a `take` of the product `left_flux[0] · edge_width` that the scatter already uses, × dt.
   - Metal: the existing kernel sources are unchanged. A separate kernel, `floodastra_edge_probe` (`kernels/edge_probe.py`), runs one thread per probed edge. It reads the buffers that passes A and R already wrote (`lf`, `evt`, `flags`, `requested`) and the stage input depth. It evaluates pass B's scale expression and writes `lf · scale · w · dt`.
   - CUDA: the same formula with CuPy array operations on the probed edges.
   - Nothing computed by the probe is read by the state update.
3. **Line definition** (`outputs/flux_lines.py`, `FluxLine`): a name, edge ids and a sign per edge. Sign +1 means the edge normal points from the "from" side to the "to" side. There are three constructors:
   - `from_cells(name, topology, from_cells, to_cells=None)`: interior edges between the two cell sets. The default "to" set is every other cell, so the line is the whole interior boundary of the "from" set.
   - `from_polyline(name, topology, cell_centroids, polyline)`: interior edges whose centroid-to-centroid segment crosses the polyline. Positive is from the left of the polyline to its right, walking from the first vertex to the last.
     - The crossings of each dual segment are counted with sign, and an edge with zero net crossings is dropped.
     - Polyline segments are half-open, so a shared vertex is counted once.
     - The sign uses the topology's own left/right cells. This includes edges swapped by `active_mask`.
   - `from_edges(name, topology, edges, sign)`: edges and signs given directly.
4. **Exchange groups.** `ControlSections.exchange_groups` maps each group name to bank-coupling pair indices. `exchange_groups_from_nodes(coupling, {name: node_ids})` builds the groups from 1D node sets, for example one set per reach. Each step uses the pair volumes from `exchange_volumes`, which are the same volumes applied to both sides. Positive is 1D → 2D. Groups may overlap. Over a partition of all pairs, the group nets sum to `exchange_1d_to_2d_m3`.
5. **Accumulation.** The device keeps running sums per probed edge and per coupling pair: Σ v, Σ max(v, 0) and Σ max(−v, 0).
   - The sums use compensated (Kahan) summation, in float32 on MLX and float64 on NumPy and CuPy. On MLX the update is one `mx.compile` function.
   - When results are read, lines and groups are formed on the host:
     - net = Σ sign · Σv
     - gross_pos = Σ over +1 edges of Σmax(v, 0), plus Σ over −1 edges of Σmax(−v, 0)
     - gross_neg is formed the same way with the two parts exchanged.
   - Gross volumes are per edge and per step, so flow that crosses back and forth across one edge appears in both.
6. **API.** `CoupledChannelSurface(..., control_sections=ControlSections(lines=..., exchange_groups=..., snapshot_interval_s=None))`. The default `None` adds no work.
   - `flux_line_volumes` and `exchange_group_volumes` return `{name: {"net_m3", "gross_pos_m3", "gross_neg_m3"}}` as host floats.
   - With `snapshot_interval_s`, the cumulative totals are copied to the host at the end of the first step that reaches each multiple of the interval, with time stamp = step end.
   - `snapshot_control_sections(t)` stores a snapshot on demand.
   - `control_section_series()` returns `{"t_s", "lines", "exchange_groups"}` as numpy arrays.
   - Other drivers use `ControlSectionAccounting` directly, with `probe_edges`, `add_line_volumes` and `add_exchange_volumes`.
7. **Scope.** The probe covers `step_triangular_surface` (HLL, orders 1 and 2). `step_triangular_surface_local_inertial` and the pipe and inlet exchanges have no probe.

## Evidence

- **Off-path identity:**
  - A coupled 1D–2D NumPy run (rain, bank exchange, 600 s, 968 steps at order 1 and 980 at order 2) gives the same SHA-256 of h, hu, hv, 1D volume and 1D discharge on R1.2 and on this branch, with control sections off and on.
  - `test_control_sections_off_and_on_leave_the_coupled_run_bit_identical` asserts this for the state and the ledger.
  - On MLX and CUDA, pass B uses atomics and is not bit-reproducible run to run. There, a one-step test compares a probed and an unprobed step at float32 round-off, as ADR-0008 does for the GPU backends.
- **Closed box split by a line** (24 × 6 cells of 10 m, 120 s; `test_closed_box_line_volume_equals_downstream_volume_change`): line net compared with the change of stored volume on the downstream side.

  | Initial state | Order | NumPy rel. difference | MLX rel. difference | Gross (to → from), m³ |
  |---|---|---|---|---|
  | dam break onto dry bed | 1 | 1.2e-8 | 7.6e-9 | 0.85 |
  | dam break onto dry bed | 2 | 5.3e-9 | 1.5e-7 | 8.9 |
  | dam break onto 0.2 m | 1 | 3.6e-9 | 2.3e-8 | 5.6 |
  | dam break onto 0.2 m | 2 | 2.1e-8 | 5.8e-9 | 14.8 |
  | tilted level, sloshing | 1 | 2.5e-8 | 1.5e-8 | 289.5 |
  | tilted level, sloshing | 2 | 8.0e-8 | 5.4e-8 | 345.4 |

  - Net volumes are 1 968 to 2 435 m³. The test asserts a relative difference below 1e-6.
  - The same holds with per-cell porosity and derived edge open fractions, for a line defined by a polyline.
- **No flow:**
  - A still pool on a flat bed, and the dry far end during a dam break, give net = gross = 0.0 exactly.
  - A lake at rest over a sinusoidal bed moves at |hu| ≈ 1e-6 m²/s from float32 rounding of h + z. The line reports gross volumes of about 1e-3 m³, which is below 1e-6 of the stored volume.
- **Exchange groups:** in a coupled overtopping run with two groups of nodes (upper, lower), the group nets sum to `exchange_1d_to_2d_m3` to a relative 1e-5 on NumPy and MLX. gross_pos − gross_neg equals net, and snapshots at 60 s intervals are cumulative.
- **Cost** (`benchmarks/bench_surface_step.py --flux-lines 4`, 1 M cells, 4 full-height cuts with 4 240 probed edges):
  - NumPy: 141–143 ms per step with and without lines (order 1), and 530–536 ms (order 2). The difference is within run-to-run spread.
  - MLX, both settings in one process, 100 steps, alternating:
    - order 1: 0.86–0.96 ms off, 0.88–0.92 ms on (−4 % to +2 %);
    - order 2: 2.05–2.11 ms off, 2.09–2.21 ms on (−0.5 % to +5.6 %).
  - MLX, separate processes per setting, 40 steps: +0.10 to +0.17 ms on 1.03–1.09 ms (order 1), and +0.10 to +0.15 ms on 2.08–2.12 ms (order 2).
  - These figures were taken with the Mac GPU shared with another run.
  - A first version used array operations for the probe and a scatter per line each step. It measured +0.4 ms (order 1) and +0.5 ms (order 2) on MLX, from about 30 small launches per step.
  - CUDA has not been measured.

## Consequences

- Cases enable the accounting by passing `ControlSections`. Results without it are unchanged.
- A case defines lines from cell classes, for example `from_cells(..., from_cells=built_up, to_cells=wetland)` for the shared boundary, or `from_cells(..., wetland)` for all inflow to the wetland. Cell ids must be in the order of the topology passed to the solver (after any reordering or cleanup).
- The CUDA probe uses array operations. If its cost matters, a CUDA twin of `floodastra_edge_probe` is the option.
- The engine has no checkpoint format. A driver that restarts a run must save the accumulator arrays (`ControlSectionAccounting.device_arrays()`: six per probed-edge set and six per coupling-pair set) and the snapshots.
