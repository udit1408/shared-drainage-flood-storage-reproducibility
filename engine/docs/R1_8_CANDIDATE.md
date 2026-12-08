# R1.8 candidate: scoped physics and accelerator qualification

Engine pin: `cfd5f3481f6ae7fe753fa1da268c06840f44d8ff`, branch `codex/r18-shoreline`.
Base R1.6.1: `4374220`; HLLC contact fix: `c0ada52`; guarded shear engine: `94f5147`.
Codex owns implementation and validation; Claude lab_research_v2 supplies brief independent review.
No tag, main push, deployment or production case migration is part of this candidate.

## Guarded shear transport

Retain HLL mass and normal-momentum fluxes, resolving tangential shear with the HLLC contact wave.
At order 2, restore HLL tangential damping near strong bores using the cell-centred weight

`s = 1 - min(1, max(Fr_L², Fr_R²)) * (1 - (h_min_star / h_max_star)^6)`.

Star depths use the larger bed. Ratios are guarded at minimum depth (normally 1e-5 m);
pairs with both star depths below it use s=1. Take the minimum over three triangular edge hops,
then share one weight across each flux edge. Recompute at both Heun stages. The exponent 6,
three-hop stencil and critical Fr=1 were fixed before the new bore/channel/shallow holdouts.
This is an independently tested SWE adaptation, not a verbatim implementation of an Euler paper.

Fr uses the stationary bed frame. The guard is rotation invariant; Galilean invariance is not claimed.
Equal star depths retain full HLLC even at Fr>=1. Strong supercritical depth contrasts can restore
HLL damping at thin sheets and wet/dry fronts. Order 1 remains unguarded HLLC.

## Moving shoreline: a fix with explicit terrain semantics

The original 5 m Thacker cap missed its 1% period gate (1.95357%). Reducing the time step or wet
threshold did not cure it; removing shallow blending worsened it. The new smooth-bed option
reconstructs h and eta together, derives and limits face bed, and includes the matching centred
bed force. Its combined pressure/source expression is evaluated before rounding:

`h_face² + (h_cell+h_face)*(z_face-z_cell) = h_cell² + (h_cell+h_face)*delta_eta`.

At constant eta this reduces to one pressure per cell. Existing masks, porosity, barriers,
hydraulic widths and donor scales remain in the balance. No water source is introduced.

Select the tested representation explicitly:

```python
topology = build_triangular_surface_topology(
    nodes, triangles, bed_elevation_m=bed, bed_reconstruction="linear")
topology = dataclasses.replace(topology, spatial_order=2)
```

With unchanged grid, duration and gates, period errors are about **0.2432% at 5 m** and
**0.1730% at 2.5 m**, reproduced on CPU, NVIDIA CUDA and Apple Metal. Depth error also improves.

**The default remains `bed_reconstruction="constant"` for supplied raster/pixel bank steps.**
Its 5 m smooth-bowl timing limit remains about 1.95%; production DEM cases do not automatically
receive the shoreline fix. Linear mode is analytically qualified for the stated smooth-bed controls,
and experimental for general raster cases. In particular, a pixel-bank case with 0.1 m floodplain
water gives ratio 0.962269, outside its existing +/-3% conveyance gate. Do not switch real cases
silently or describe linear mode as universally superior.

## Executed qualification

Immutable 54-file engine snapshots on Mac and GPU host B:

- **290 selected CPU checks pass**, with four explicit skips: two unavailable-CuPy checks and two
  historical R1.5 bitwise checks. New R1.8 reference hashes and unchanged full-array transition bounds pass.
- **112 CUDA checks pass**, including standalone weighted flux, fused/reference features and LTS
  at both bed modes, strong/moderate bores, mixed-dtype fallback, shoreline and lake controls.
- **109 Metal checks pass** on the human-approved free Mac slot, with counted native execution.
- Independent NumPy/CUDA and NumPy/Metal arrays pass the unchanged parity gates in both modes.
- All five independent NumPy stress-case arrays and seeded random fluxes in constant mode are
  bitwise equal to guarded pin `94f5147`; this is sampled numerical equivalence, not identical source files.
- Earlier 12-case long CPU conveyance qualification at `94f5147` is retained separately, not counted
  as a current-pin rerun. Its production offsets were 0.886173 / 0.769670 / 0.765835 / 0.769647.
  The 0.75 floor was chosen after exploratory measurements and is a regression bound, not field accuracy.

CUDA/Metal pack eight gradient components plus the sensor into one buffer, preserving Metal's
31-buffer LTS limit. Cache identity includes bed mode. Source receipts verify no change during runs.
All NVIDIA jobs used ci-host; shared production services were untouched.

## Long float32 runs need declared precision

Plain float32 is not guaranteed to close a 1 ppm volume ledger. The first-order bore loses 1.44 ppm
(pre-guard c0ada52: 1.42 ppm); long oblique constant/linear runs lose about 20.46/16.82 ppm relative to
inflow. These failed diagnostics are retained, not counted as passes or hidden by wider gates.

Use the existing compensated depth carry for strict long-run ledgers. Coupled applications expose
`surface_compensated=True`. Standalone surfaces can use `LocalTimeStepper` with one level and
`LtsOptions(levels=1, ratio=1, compensated=True)`; set its CFL explicitly to match the chosen controller.
Matched-CFL full-channel controls and their actual residuals are recorded in the independent report.
No global water-volume rescaling is used.

## Scope and evidence

The audit is in `$HOME/Documents/FloodAstraPlus-codex-conveyance/diagnostics/conveyance/`:
`R18_INDEPENDENT_REVIEW.md`, `qualification_cfd5f34.json`, native execution/source receipts,
raw failed experiments, independent arrays and parity comparisons. Claude's delta review is PASS
for this declared scope; it relies on executed parity for the shader code, not a line-by-line shader audit.

The previous 94f5147 fixed-state GB10 benchmark cost 0.240 ms versus 0.175 ms for unguarded c0ada52
(about 37.5% overhead). That is not a timing measurement of this later bed-mode implementation or
an end-to-end speed claim. Raster stair walls, under-resolved oblique banks and untested real-case
linear adoption remain limitations. Surat/MIKE+ intermodel benchmarking and published case migration
remain separately deferred; Navsari stays on R1.5 and the IRS paper on R1.2.
