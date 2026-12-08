# FloodAstra+ releases

Naming: R<major>.<minor>[.<patch>].
- **Major:** new physics, or results change across cases (re-validation required).
- **Minor:** new capability or speed-up within result tolerance.
- **Patch:** bug fix with validated results unchanged.

A release is a git tag on a commit that passed the Mac pre-push gate and DGX CI. Tags are never moved.
Between releases, refer to commit hashes only; unreleased work is not cited.
Cases are tagged `<case>-R<x.y>` (e.g. `surat-R1.0`); a case-only input change adds `-c<n>`.
Runs are named `<case>_<scenario>_<release>[_<event>][_<experiment>-<setting>][_<host>]`; branches, worktrees and the rest are in `NAMING.md`.

## R1.9 (2026-11-03; local annotated release)

Package version 1.9.0. Engine source = 5edbc09 + version string. This is the engine of the IRS / shared-capacity paper: every paper run used 5edbc09 or its parent 46ef3d3, and the parent differs only by the optional Metal soil step below.

Changes from R1.8.2:
- Soil storage (9251f1e, 34b4bed), an explicit option:
  - storage-driven Horton infiltration with field-capacity drainage and a closed lower boundary;
  - separate S, Fcum and Dcum ledgers;
  - soil state bound to coupled runs, with a shared native-ID layout.
  - Off unless a case configures it; R1.8.2 results without soil are unchanged.
- Representable soil transfer (46ef3d3):
  - the surface-to-soil transfer is exact in float32 (Sterbenz) and soil and ledgers are credited the actual amount;
  - pending demand is never water;
  - scalar flux ledgers are stabilised.
  - Soil balance closes at about 1e-8 of infiltration.
- Optional native Metal soil recovery (5edbc09). FLOODASTRA_METAL_SOIL_RECOVERY=1 enables it; the default is off.
  - 0 ULP against the reference path on 16M given-input cell cases.
  - Wet Gurugram ABBA: 4.398 to 3.069 ms/step.

Gates (on 5edbc09):
- Mac complete suite, native recovery on: 613 tests, 0 failures, 0 errors, 9 skipped, exit 0, source unchanged, 775 s.
- DGX complete suite (GPU host B, ci-host, --mlx-via-cupy): 600 tests, 0 failures, 0 errors, 10 skipped, exit 0, source unchanged, 1482 s.
- Evidence: lab_research/bridge/night_20261101/timestep_review/full_mac_candidate_v2 and full_cuda_candidate.
- Strict-policy Gurugram August 24 300-step gate with the native kernel called 300 times: PASS.
- Production precision: plain float32 with the mass residual reported.

Sign-off: tagged by Claude (lab_research session e523d2f3) on Udit's instruction of 3 Nov 2026 ("take control and you tag it"). This replaces the joint Claude-Codex sign-off for this release. Codex's gate evidence above is unchanged.

## R1.8.2 (2026-11-01; local annotated release)

Package version 1.8.2. Apple-GPU (MLX/Metal) speed-up of R1.8.1; results unchanged.

Changes from R1.8.1 (MLX path only; CUDA and NumPy paths unchanged):
- The R1.8 hydrostatic shock sensor runs as two native Metal kernels (kernels/metal_shock.py):
  a 1-hop initial minimum, then the exact two-hop minimum. They replace the array-level stencil and
  the per-stage concatenate. Same operation order as core/shock_sensor.cell_shear_weights; FP
  contraction off. FLOODASTRA_METAL_SHOCK=0 restores the reference path.
- The CuPy test shim (mlx.core stand-in under --mlx-via-cupy) never takes the native path.

Equivalence:
- sensor weights: 0 ULP against the MLX reference on 8 fixture cases and 64 evolved states;
- stride-9 pack: bitwise equal to the reference concatenate at EVERY call inside real steps (60
  calls per global mode over 30 steps, both Heun stages; 240 calls on the LTS path);
- full-step states: within the state ceilings. Strict repeat envelope: 1 of 36 groups at 2 vs 1 ULP
  (5 repeats), attributed to the unchanged atomic pass B, given the bitwise pass-A inputs above.
- NaN states: metal::max/min drop NaN where MLX propagates it, so a weight can be finite on an
  already-failed state. Bitwise parity holds for finite states.

Gates:
- Mac complete pre-push suite on 369e641: 534 passed, 7 skipped, exit 0, source unchanged (61b477f: 530/7).
- DGX complete suite on 369e641 (GPU host B): 522 passed, 9 skipped, exit 0, source unchanged.
- Cold review: approve with fixes. F1 (CuPy-shim regression), F2 (tests: 0 ULP, pack vs reference), F3 (every pack call bitwise in real steps), F4 (version, notes, tools) all addressed in 369e641.
- Full Gurugram wet pipeline on Mac (Codex measurement): 4.709 to 2.817 ms/step (1.67x), max depth difference 0.063 mm.

Speed (Gurugram G2026_0707, 500 steps, first 100 excluded, Mac M3 Ultra): R1.8.1 5.28 to
R1.8.2 3.69 ms/step (1.43x). R1.6.1 is 3.21. This is a dry-prefix window; wet-phase timing not yet
measured.
Tools: tools/perf/ (full-step envelope, evolved-state sensor check, matched benchmark).

## R1.8.1 (2026-10-31; local annotated release)

Package version 1.8.1. Speed-up of R1.8 on NVIDIA; results unchanged. Engine source is
commit 7b1fed2 plus this version/metadata change.

Changes from R1.8:
- The shock-guard weight is stored in gradient slot 8 (stride 9), so edge-flux kernels read
  it with the gradients instead of from a separate array.
- The guard (1-hop minimum, then two-hop expansion) runs as two fused raw CUDA kernels
  inside the fused surface step instead of the separate `cuda_shock` passes. Arithmetic is
  the same float32 sequence; the reference path (FLOODASTRA_CUDA_FUSED=0) is unchanged.
- Production precision amendment of 31 Oct 2026 (see R1.8) is recorded here as well.

Equivalence and qualification:
- Gradient arrays captured from identical states with R1.8 and 7b1fed2 are bit-identical:
  48/48 arrays (2 meshes x 8 states x {cell-edge gather, edge atomics, LTS}, with an
  active mask), all nine slots.
- New parity test: fused slot 8 equals `cuda_shock.weights` bit for bit, with and without
  cell_edges; slots 0-7 untouched.
- DGX CUDA complete suite on 7b1fed2: 521 passed, 8 skipped, source unchanged, exit 0.
- Mac pre-push complete suite: see the tag annotation.

Speed (Houston core, 1000 steps, GPU host B GB10, plain float32): R1.8 21.9 ms/step,
R1.8.1 18.5 ms/step (measured at 9052c27; later commits change caching only).
R1.6.1 on the same test is 13.1 ms/step; the remaining gap is the HLLC flux work and the
shock guard, which runs at every Heun stage.

## R1.8 (2026-10-30; local annotated release)

Package version 1.8.0. Scoped solver release, not a production deployment. Both Codex and
Claude lab_research_v2 sign off the validated default and the limits below. The tag is
created only after the complete Mac pre-push and DGX CUDA gates pass. No main push,
automatic case rerun or replacement of published case results is included.

Changes from R1.6:
- Includes the R1.6.1 correction to blocked-face pressure at spatial order 2. R1.6 could
  cancel the pressure gradient when open fractions were supplied; this can materially
  change flows through obstructed or porous cells.
- HLLC tangential transport reduces excessive numerical shear diffusion. HLL mass and
  normal flux formulas are retained, with a hydrostatic pressure-ratio/Froude guard for
  strong bores at order 2. This can materially change channel conveyance; it is not a
  promise of bit-identical R1.6 flood maps. Existing bank exchange, network and LTS work
  is retained. Each case needs a separately recorded rerun before citing R1.8 results.
- Optional `bed_reconstruction="linear"` reconstructs depth and level with a paired bed
  source. It passes the smooth Thacker shoreline benchmark at 5 m and 2.5 m on CPU,
  NVIDIA and Metal (period errors about 0.243% and 0.173%, against the unchanged 1% gate).

Released scope:
- `bed_reconstruction="constant"` remains the default and preserves supplied raster
  bank steps. Its sampled NumPy outputs match guarded candidate 94f5147 bit for bit.
  **The default retains the 5 m Thacker phase error of about 1.95%.** The shoreline fix
  applies only when linear mode is chosen explicitly.
- **Linear mode is experimental, restricted to smooth-bed research controls. Do not
  apply it as a general raster-terrain upgrade.** A shallow pixel-bank case returns
  conveyance 0.962269 and fails the unchanged +/-3% target. That result is retained.
- **Long production GPU runs must use compensated depth accounting**: coupled runs
  `surface_compensated=True`; standalone runs the existing one-level LocalTimeStepper
  with compensated=True and an explicit matching CFL. Plain float32 long oblique runs
  fail the 1 ppm ledger (about 20.5/16.8 ppm for constant/linear); matched-CFL compensated
  controls pass, worst residual 3.03e-8. No volume rescaling or relaxed ledger is used.
  **Amended 31 Oct 2026 (Udit Bhatia):** production field runs use plain float32 at full
  GPU speed and report the mass residual of every run. Plain drift (about 2e-5) is about
  two orders below field-case residuals (about 1e-3 on Houston). Compensated mode is
  required only where the strict 1 ppm ledger is the test. On Houston the one-level
  compensated stepper costs about 1.8x the run time.
- The shock guard damps tangential correction when hydrostatic depth contrasts combine
  with sufficient Froude strength. Fr>=1 alone does not disable HLLC: equal star depths
  retain full correction. Narrow or oblique staircase channels still lose conveyance;
  the hardest 45-degree offset returns about 0.766. Its 0.75 floor is a regression bound
  selected after exploration, not a field-accuracy claim.

Qualification of engine cfd5f34 (release changes only the package version and metadata):
290 selected CPU checks, 112 CUDA checks and 109 Metal checks pass; four CPU skips are
explicit (two historical R1.5 checks, two unavailable-CuPy checks). Independent arrays
pass the unchanged parity gates in both bed modes. Five full 5400 s GPU channel controls
pass in compensated mode at matched CFL .65. The historical R1.5 hashes and reviewed
R1.8 transition bounds are preserved. Final complete-suite gate receipts identify the
release commit separately; these selected counts are not mislabelled as full-suite CI.

Evidence: `docs/R1_8_CANDIDATE.md`, `docs/R1_8_SIGNOFF.md`, and the hash-manifested audit at
`$HOME/Documents/FloodAstraPlus-codex-conveyance/diagnostics/conveyance/`.
No new whole-event speed claim is made. Surat/MIKE+ benchmarking and general raster
linear-mode adoption remain deferred. Existing main/case versions and published results
are not migrated by this tag.

## R1.6.1 (2026-10-27; tag `R1.6.1`)

Fix: **blocked-face pressure with `edge_open_fraction` at spatial order 2.** The blocked-face
traction subtracts each open face's share of the cell's own hydrostatic pressure, an identity
(sum over a cell's faces of p n L = 0) that needs one depth per cell. R1.0-R1.6 used the
second-order (MUSCL) face states, which cancelled the pressure gradient in smooth water at
order 2 whenever `edge_open_fraction` was set, even with every value 1.0 (tilted surface in a
closed box: du/dt 5e-8 instead of g dEta/dx = 9.8e-3 m/s2). Now the cell-centre depths are used
in the reference, Metal and CUDA paths. Unchanged: runs without `edge_open_fraction` (bit-identical),
and order-1 runs (the face states are the cell depths there). Affected cases: Gurugram (all runs,
order 2), Navsari (order 2); not Surat, irs_global or the kit demo (no open fractions).
Tests: `tests/analytic/test_open_fraction_pressure.py` (NumPy, MLX, CuPy).

## R1.6 (2026-10-27; tag `R1.6`)

Minor release. **Default-on changes on the no-LTS (global step) path** — results differ from R1.5:
- **Bank-exchange momentum (ADR-0017):** captured water removes its share of the 2D cell's
  momentum; released water brings none. Physics change. `exchange_momentum="legacy"` restores R1.5.
- **Fused 1D network kernel (ADR-0016) on MLX / CuPy float32** (`network_fused=None`): all explicit
  sub-steps of a surface step in one launch. Round-off-level differences (parity tolerances 2e-6 of
  volume, 5e-5 of discharge); `network_fused=False` restores the R1.5 loop. NumPy unaffected.

Everything else is off without LTS: with `exchange_momentum="legacy"` and `network_fused=False`
(or NumPy) the no-LTS path is bit-identical to R1.5 (cold-review case: culvert + tidal flap,
with and without dry V nodes; h, hu, V, Q). In particular the node-storage 1D bound, the structure
cap, the crest-aware exchange cap and the exchange time-scale cap are on with LTS only.

Reproducibility: GPU runs (MLX / CuPy) are **not bit-reproducible**, as since R1.5 — float atomics
in the surface passes R/B, the bank-exchange donor sums and MLX scatter-adds sum in a different
order on each run. They agree to float32 round-off per step, but the differences grow in sharp
transients. NumPy runs are bit-reproducible. Measured noise floor, two identical LTS runs on
Navsari, 835-840 min: depth p99 0.33 mm, 3,464 cells > 1 mm, 20 links > 5 % of peak. Acceptance
thresholds (score_v2, ADR-0006) must sit above the noise floor. A deterministic mode (per-cell
gathers over `cell_edges` for passes R/B, segment sums for the exchange) is planned for R1.7.

Known limitation, LTS only (ADR-0014; off without LTS): the structure head cap is dt-biased on
structure peaks when the 1D sub-step is much longer than the structure time scale. Cold-review
case, a chain of 3 parallel culverts through 7 short nodes: peak Q +11 to +27 % at sub-steps of
0.02-0.2 s; at most +0.3 % (peak head <= +0.9 mm) at 0.005-0.0084 s (Navsari's sub-step). Without
the cap the same chain is +180 to +800 %. **Users with multi-gate or culvert chains under coarse
LTS steps should check structure peaks against a fine-step run** (e.g. `lts_network_substep="fine"`
with a smaller `cfl_2d`, or the global step).

Evidence to follow (runs queued on the tag commit, or on 0d1ab69 whose no-LTS and MLX code paths
are identical to it; the tag-commit hash is in the run names where they run on it):
- Surat ×1.0, momentum fix against `exchange_momentum="legacy"`, same commit and host (GPU host C):
  `surat_S2_dev-<tag>_EXP-final_arc` vs `surat_S2_dev-<tag>_EXP-legacy_arc`,
  `surat_S3_dev-<tag>_EXP-final_arc` vs `surat_S3_dev-<tag>_EXP-legacy_arc`, and `surat_B_dev-<tag>_EXP-final_arc`.
- Navsari D015 full-event noise floor, two identical LTS runs on the Mac:
  `navsari_BUD_BTr2_R1.60d1ab69_LTS_D015_rep1`, `..._rep2`; the result replaces NOISE_FLOOR_D015.

Opt-in:
- **Multi-level local time stepping (ADR-0014, `lts_levels=K|"auto"`):** dyadic dt classes up to 8
  levels, conservative interface flux accumulation, stage boundaries per level sub-step,
  wetting-front levels, guard, compensated depth updates, sub-step maxima, nested compact domains;
  NumPy reference and fused Metal / CUDA kernels (global-step kernels token-identical to R1.5).
  Coupling with LTS (decision 8, defaults with LTS): bank cells' step <= exchange time scale
  (`lts_exchange_cfl`), 1D network co-stepped with the exchange, 1D sub-step <= finest surface step,
  structure head cap, crest-aware exchange (exact free-overfall drainage), node-storage 1D bound.
- **Semi-implicit 1D network (ADR-0018, `network_solver="semi_implicit"`).**
- **Compensated global step (`surface_compensated=True`):** Kahan carry on depth incl. infiltration.
- **Coupled run loop (ADR-0019, `floodastra.cases.run_coupled`).**
- **Node-link importer (ADR-0015):** `io.nodelink.build_nodelink`, `attach_bank_interfaces`.

Evidence (to be regenerated on the final commit before tagging; cold review 27 Oct):
- Tests: Mac (NumPy + MLX) all pass on the final commit (see the hand-over); CUDA suite on GPU host A / GPU host C: pending.
- Surat B / S2 / S3 x0, x0.25, x1.0 with the momentum fix against R1.2 / R1.5: produced on 9586e44
  (IRS net non-designated relief within 0.003 Mm3, RMSE <= 1.8 mm); to be rerun on the final commit.
- Surat S3 with LTS against ADR-0006: pending (final commit).
- Navsari D015 LTS against no-LTS (a82430a), score_v2 and exclusive timing: to be rerun by Navsari
  on the final commit (earlier passes were on c9d930f and c48ab44 and are not carried to the tag).

## R1.5 (2026-10-25)

Speed release (package version 1.5.0). Results agree with R1.4 within ADR-0006 tolerances, not bit for bit. NumPy is hash-identical; GPU differences are at float32 round-off.

Changes:
- CUDA surface (ADR-0011): one edge pass with no per-edge stores, a donor-limiting correction on over-drawn cells, exact dry-edge and wet-only gradient skips, packed edge data, sources fused into the last cell update. Metal unchanged.
- Fused soil infiltration and drain sub-steps on MLX and CUDA (ADR-0012). The reference array paths are kept (`fused=False`, `fused_kernels=False`).

Evidence:
- DGX benchmark, 1.6 M cells: order 2 is 1.44x (all wet) to 2.38x (wet fraction 0.3) faster; order 1 is 1.84-2.27x.
- Full Surat S3 event on DGX (spark-9474): 52.8 → 35.4 min (1.49x); steps 214,754 vs 214,756.
  - Max-depth difference vs Mac R1.2: max 9.7 mm, RMSE 0.03 mm, CSI 1.00000.
- Infiltration overhead +112 % → +15-17 % (MLX), +103 % → +20-21 % (CUDA).
- Gurugram drain step: 31 → 10 ms (MLX), 99-124 → 7-14 ms (CUDA).
- Tests: Mac 284 passed; DGX CI 283 passed.

## R1.4 (2026-10-24)

Minor release (package version 1.4.0). With the drain network off, simulated states are identical to R1.3.

Changes:
- Storm-drain network coupled to the 2D surface (ADR-0010; `CoupledChannelSurface(drain_network=DrainNetworkSpec(...))`, or `DrainNetwork.step` for case-side drivers):
  - weir/orifice inlets;
  - circular pressurised and open rectangular links (local inertial, capacity cap);
  - fixed-head outfalls with flap gates;
  - surcharge returned to the surface;
  - sub-stepping from the network geometry.
- Ledger entries `drain_capture/return/outfall/storage_m3`.

Evidence:
- Drains off: states bit-identical to R1.3.
- Inlet weir and orifice drawdown match analytic solutions to 1e-5; full-bore pipe flow matches Manning to 1e-7; coupled mass balance closes to 6e-7.
- Tests: Mac 272 passed; DGX 1 260 passed (CUDA; 13 MLX-only skipped).
- Gurugram stage-1 network (37,538 links): drain balance exact; per-step cost about 2x without drains on MLX.

## R1.3 (2026-10-24)

Minor release (package version 1.3.0). With the new option off, simulated states are identical to R1.2 and R1.2.1.

Changes:
- `SurfaceForcingBuilder(rainfall_cell_factor=...)`: a per-cell multiplier on the rain rate, e.g. rain on donor (built-up) cells only for flow attribution. The rain ledger uses the factor-weighted area.

Evidence:
- A factor of 1 everywhere gives states identical to uniform rain (NumPy).
- Masked rain falls only on masked cells; volume balance closes to 1e-5 (NumPy, MLX).
- Tests: Mac 261 passed; DGX CI 260 passed.

## R1.2.1 (2026-10-24)

Patch release (package version 1.2.1); simulated states identical to R1.2.

Changes:
- Flux lines and 1D-2D exchange groups (ADR-0009). They accumulate net and gross volumes across edge sets, defined from cell sets or polylines, and exchange by node group, with hourly snapshots. Output only.

Evidence:
- States (h, hu, hv, 1D volume and discharge) hash-identical to R1.2 with the feature off and on (NumPy, orders 1 and 2).
- Line volume vs downstream mass change: relative difference below 1e-7 (NumPy, MLX).
- Tests: Mac 257 passed; DGX CI 256 passed (CUDA included).

## R1.2 (2026-10-24)

Frozen baseline for the Surat IRS paper (package version 1.2.0).

Changes:
- 1D sections continue with vertical walls above the processed top (`SectionTable.from_processed(above_top="walls")`); R1.0 extrapolated width linearly, so storage width did not match dA/dh.
- Infiltration with finite soil storage (Horton, cumulative-infiltration form), off by default (ADR-0008).
- Surat case fix (`surat-R1.2`): MIKE+ h-points matched at 6-digit chainage precision; a third of the grid points, including all Creek11 sills, had been dropped.

Validation (Surat, CFL 0.65):
- Flood reports: July 2026 48/53 (90.6 %); June 2025 62/85 (72.9 %); both equal to MIKE+.
- Against MIKE+, maximum depth: S3 CSI 0.943, bias +0.001 m, MAE 0.082 m; S2 CSI 0.941, bias -0.004 m, MAE 0.085 m.
- Creek levels at the end of the event: MAE 0.159 m (S3) and 0.157 m (S2); Creek5 0.16 m (R1.0: 0.33-0.38 m).
- IRS accommodation, S3: 13.30 against MIKE+ 13.35 M m3.
- Tests: Mac 229 passed; DGX CI 228 passed.

## R1.1 (2026-10-24)

Speed release (package version 1.1.0); results unchanged within ADR-0006 tolerances.

Changes:
- Edge pass stores two floats per edge for the right state (the right mass flux equals the left one).
- Metal: edge pass without atomic outputs or zero-fill; donor requests summed in a separate gather pass. Float atomics are emulated on Metal, so this is a Metal-only gain; CUDA keeps hardware atomics.
- CFL 0.65 validated for order 2 on Surat.

Evidence:
- Mac (M3 Ultra) step, 1.6 M cells: order 2 2.96 -> 2.16 ms; order 1 1.31 -> 0.92 ms.
- DGX (GB10) step, 1.6 M cells: order 2 5.91 -> 5.71 ms; order 1 2.30 -> 2.20 ms.
- Surat S3, CFL 0.65, full event: Mac 19.9 min; max-depth difference against R1.0 0.9 mm.
- Mac vs DGX (S3, CFL 0.65): max-depth difference 6.4 mm, RMSE 0.02 mm, 17 of 1.66 M cells above 2 mm.
- Tests: Mac 215 passed; DGX CI 214 passed.

## R1.0 (2026-10-23)

First validated release (package version 1.0.0).

Capabilities:
- 2D shallow water on triangles, second order (MUSCL + Heun, shallow blend), fused CUDA/Metal kernels.
- Characteristic stage boundaries.
- 1D network: local inertial + advection, tabulated conveyance, structures.
- Conservative semi-implicit 1D-2D bank exchange.
- Rain, infiltration, evaporation, inflows and point sources.
- Class accounting.

Validation: Surat (`surat-R1.0`) against MIKE+.
- Maximum depth: CSI 0.93-0.94, bias about -0.01 m, MAE about 0.09 m.
- Flood volume within 1-5 %.
- Creek levels: MAE about 0.18 m.
- Mac vs DGX: max-depth difference 0.65 mm, identical step count.

See `PRODUCTION_STATUS.md` and ADR-0007.
