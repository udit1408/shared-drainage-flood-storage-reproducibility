# Surat creek levels: FloodAstra+ 1D vs MIKE+ (2026-10-24)

Branch `r1.2-creek1d` (from R1.0). The question: why FloodAstra+ creek levels differ from MIKE+
(about 0.18 m MAE coupled, 0.33 to 0.38 m on Creek5, with Creek5 and Creek11 draining more than
MIKE+). Rule followed: fix only physics, numerics or geometry-processing defects. No roughness or
coefficient was tuned. MIKE+ is a benchmark here, not ground truth.

## Method

- Forced 1D runs only (`irs_surat/case/forced_1d.py`, numpy backend, S3 and S2, 14 h). Lateral
  exchange, boundaries and the hotstart come from MIKE+; the network is the only free part.
  Production settings: `--advection 1 --roughness mike` (the `run_case.py` defaults).
- The case code was not edited. Copies with instrumentation (time-mean MAE, bias per hour,
  profile at a chosen hour, `--out` csv) are in `/private/tmp/claude-501/creek1d/case/`.
  `surat_case_orig.py` is the unmodified case and `surat_case.py` is the patched one. Both only
  change `LAB` to an absolute path.
- Metric: per-reach level MAE and bias against MIKE+ at every h-point that has a MIKE+ item. It is
  reported hourly and as a time mean over hours 1 to 14, not only at the end of the event.
- Note: the brief's 0.217 m baseline is the hour-6 mean with `--roughness global` (the
  `forced_1d.py` default). With production roughness (`mike`) the R1.0 baseline is worse; see below.

## Root cause: a third of the creek h-points were silently dropped (case code)

`surat_case.build_network` decides which MIKE+ grid points are h-points like this: it checks
whether `(reach, round(chainage, 3))` matches the chainage in a `WaterLevel:<reach>:<chainage>`
result item. MIKE+ writes those item chainages to **6 significant digits** (`12307.3` for the grid
point at 12307.258, `6748.96` for 6748.957128998576). Any grid point whose chainage needs more than
6 digits was therefore not treated as an h-point. Its cross section was dropped from the network,
and the link ran straight past it.

| reach | MIKE+ h-points | in R1.0 network |
|---|---|---|
| Creek11 | 75 | 35 |
| Creek1 | 84 | 53 |
| Creek5 | 54 | 43 |
| Creek2, Creek4, Creek_Connection, Branch, Tapi | 31, 38, 14, 60, 611 | 30, 37, 13, 59, 608 |

Most of the dropped sections are the surveyed or redesigned sections, which have non-round
chainages. On Creek11 they include every sill that holds a pool: 6748.96 (bed 4.59), 7485.18
(5.51), 9907.58 (4.61), 10820.5 (4.51), 11019.9 (4.88), 12671.1 (4.34) and 15281.6 (2.85). With
those sills missing, the links interpolate a low bed across them, so the pools drain. The Creek5
outlet joins Creek11 at 12491.62 and is backwatered by it, so Creek5 drains too: at hour 14, Creek5
from 11 km to 13 km sat 1.7 to 2.8 m below MIKE+.

The same defect also causes these:

- In the forced runs, MIKE+ lateral exchange at the dropped h-points was lost.
- In coupled runs, bank links attach to the nearest surviving node.
- The hotstart discharge is zero on any link whose mid-chainage no longer matches a MIKE+ Q-point.

This is a geometry-processing defect. Its effect matches the symptom: Creek5 and Creek11 drain
more than MIKE+.

### Fix (case code, not applied; patch below)

Match grid points to result items within the 6-digit precision. Key the h-points by the item's
chainage, which is the key that `initial_levels`, `forced_1d` and the result comparisons already
use. Links keep the exact grid-point chainages for length and geometry. After the patch, every
h-point is present except duplicated junction ends: Creek11 73 (2 junction ends), Creek5 54,
Creek1 83. Link inverts equal the MIKE+ Q-point bed levels (`gridpoints.csv` z) to 0.000 m, and
node inverts match the h-point beds except at the two junction nodes (deepest connecting section,
by design). The total link length per reach equals the reach length (Creek5 12960.0 m, Creek11
17036.546 m).

```diff
--- a/irs_surat/case/surat_case.py
+++ b/irs_surat/case/surat_case.py
@@ -146,10 +146,21 @@
     reaches = json.load(open(EXP / f"network_{run}/reaches.json"))
     header = _results_header(scenario)
     h_cols = {c for c in header if c.startswith("WaterLevel:") and "'" not in c}
-    h_keys = set()
+    # MIKE+ result item names carry the chainage to 6 significant digits (e.g. "12307.3" for the
+    # grid point at 12307.258), so grid points are matched to items within that precision and keyed
+    # by the item's chainage (the key every results lookup uses).
+    h_chs: dict[str, np.ndarray] = {}
     for c in h_cols:
         _, reach, ch = c.split(":")
-        h_keys.add((reach, round(float(ch), 3)))
+        h_chs.setdefault(reach, []).append(float(ch))
+    h_chs = {k: np.unique(np.array(v)) for k, v in h_chs.items()}
+
+    def h_key(reach: str, ch: float):
+        cands = h_chs.get(reach)
+        if cands is None:
+            return None
+        c = float(cands[int(np.argmin(np.abs(cands - ch)))])
+        return (reach, round(c, 3)) if abs(c - ch) <= max(1e-3, 6e-6 * abs(ch)) else None
     folder = "baseline_200m2" if scenario == "B" else "trapezoidal_scenario_200m2"
     proc = pd.read_csv(EXP / folder / "network" / "processed_sections.csv")
     topo = TOPO_BASE if scenario == "B" else TOPO_TS
@@ -228,7 +239,7 @@
         pts = gp[group == r_idx]
         if len(pts) != r["n_gridpoints"] or (pts["reach"] != name).any():
             raise ValueError(f"grid point grouping mismatch for sub-reach {r_idx} ({name})")
-        hpts = [row for row in pts.itertuples() if (name, round(row.chainage, 3)) in h_keys]
+        hpts = [row for row in pts.itertuples() if h_key(name, row.chainage) is not None]
         prev = None
         for k, row in enumerate(hpts):
             if k == 0:
@@ -238,7 +249,7 @@
             else:
                 key = (name, round(row.chainage, 3))
             idx = node_for(key, (row.x, row.y), table_for(name, row.chainage), row.z)
-            hpoint_node[(name, round(row.chainage, 3))] = idx
+            hpoint_node[h_key(name, row.chainage)] = idx
             if prev is not None:
                 prow, pidx = prev
                 length = max(row.chainage - prow.chainage, 1.0)
```

The patch file is also at `/private/tmp/claude-501/creek1d/surat_case_hpoint.patch`. Because of
the shorter links (down to about 12 m), the forced run takes about 185k steps instead of about 10k,
and each run takes about 50 s on numpy. The coupled run's 1D sub-stepping cost grows by the same
ratio.

## Numbers (forced 1D, advection on, roughness `mike`, MAE in m)

| S3 | time-mean all reaches | hours 1-6 | Creek5 | Creek11 | Creek1 | Creek2 | Creek4 | final hour (mean over reaches) |
|---|---|---|---|---|---|---|---|---|
| R1.0 engine + R1.0 case | 0.316 | 0.237 | 0.553 | 0.596 | 0.275 | 0.329 | 0.494 | 0.552 |
| R1.0 engine + h-point patch | 0.154 | 0.163 | 0.328 | 0.178 | 0.104 | 0.181 | 0.224 | 0.139 |
| this branch + h-point patch | 0.158 | 0.166 | 0.347 | 0.190 | 0.109 | 0.180 | 0.220 | 0.14 |

S2: the R1.0 case gives 0.318 time-mean (Creek5 0.505, Creek11 0.631). The patched case on this
branch gives 0.147 (Creek5 0.266, Creek11 0.180).

With the brief's settings (`--roughness global`, 6 h), the hour-6 mean goes from 0.217 to 0.138.

Creek5 and Creek11 by hour (S3, hours 1 to 14):

- Creek5, R1.0
  - MAE: 0.47 0.54 0.63 0.65 0.60 0.56 0.54 0.50 0.47 0.46 0.48 0.53 0.62 0.70
  - bias: +0.14 ... +0.42 ... +0.02. The reach-mean bias is mixed in sign: the upper reach is high
    and the lower 2 km is up to 2.8 m low.
- Creek5, patched case on this branch
  - MAE: 0.44 0.50 0.58 0.56 0.50 0.42 0.35 0.28 0.23 0.21 0.21 0.19 0.19 0.20
  - bias: equal to the MAE, so it is now uniformly positive.
- Creek11, R1.0
  - MAE: 0.19 0.29 0.36 0.42 0.42 0.41 0.39 0.41 0.50 0.68 0.88 1.02 1.14 1.24
- Creek11, patched case on this branch
  - MAE: 0.14 0.21 0.24 0.27 0.28 0.27 0.25 0.22 0.18 0.16 0.16 0.11 0.08 0.10
  - At hour 14, every h-point is within 0.12 m of MIKE+, except 9908 and 10400 (+0.22 and +0.24,
    in a pool between sills), 13008 to 14576 (-0.20 to -0.28) and the sill at 15281.6 (-1.0, a
    transcritical drop).

## Hypotheses checked

1. **Conveyance radius and marker clipping.** The MIKE+ processed tables
   (`processed_sections.csv`) already carry MIKE's own radius, which is the radius MIKE uses, with
   the section clipped by markers 1 and 3. They also carry its conveyance factor:
   `A R^(2/3) / resistance` reproduces it to 2e-16. Both models therefore use the same radius
   definition and the same clipping. There is no additional storage on Creek5 or Creek11
   (`additional_storage_area` = 0). Back-calculated conveyance, K_ours(face level) / (|Q_MIKE| /
   sqrt(S_MIKE)) on Creek5 at hour 3, is 0.85 to 1.10 on most links of the n = 0.08 reach (5.5 to
   13 km). The ratio scatters widely in the lined n = 0.012 reach, where the flow is
   near-critical (see "Remaining difference"). No defect.
2. **Section interpolation along links.** The link geometry is the processed section
   interpolated at mid-link at equal depth above the interpolated bed. The link invert therefore
   equals the MIKE+ Q-point bed (`gridpoints.csv` z) exactly on every Creek5 and Creek11 link. A
   docstring in `table_for` says "absolute levels", but the code interpolates at relative depth
   (cosmetic only). The real geometry defect was the missing h-points, above.
3. **Inverts, slopes, chainages, link lengths.** After the patch, the node and link inverts equal
   the MIKE+ grid-point beds, and the link lengths sum to the reach lengths. There is no
   off-by-one. Before the patch, links spanned the dropped h-points, so lengths and inverts were
   right only at the surviving points.
4. **Node storage width.** The node width is MIKE's processed storage width, with no additional
   storage. The plan length is half of each adjacent link, as in MIKE. The one engine-side issue is
   above the top of the processed table, where `SectionTable.from_processed` extrapolated the
   width, radius and conveyance linearly from the last two levels, while the area was extended
   prismatically with the top width:
   - So dV/dh = W_extrapolated was not equal to dA/dh. The storage width grew without limit:
     Creek11 0+000 gives 95 m against a top width of 65 m at 1.5 m above the top, and 11019.9
     gives 229 m against 113 m.
   - MIKE+ levels exceed the processed top at many Creek5 and Creek11 sections (for example,
     Creek5 2600 top 6.48 with WL up to 7.55, and Creek11 8870.9 top 3.92 with WL up to 7.13).
   - In a coupled model, this width growth counts floodplain storage a second time, because the
     2D mesh beyond the bank already holds it.
   - The engine's own raw-section convention (`section_properties`) is vertical walls at the
     section ends.

   **Fixed in the engine:** the default is now vertical walls (W = W_top, A = A_top + W_top dh,
   R = A / (P_top + 2 dh), K = K_top (A/A_top)(R/R_top)^(2/3)). The old behaviour remains
   available as `above_top="linear"`. The effect on the forced Surat runs is small: +0.004 m
   time-mean against MIKE+ (Creek5 0.328 to 0.347, Creek11 0.178 to 0.190). The change was made
   for consistency, not for agreement with MIKE+.
5. **Outlet and boundary handling, structures.**
   - Creek5 0+000 is a fixed 8.0 m level. MIKE+ holds 8.00 m at every hour, and ours is
     identical.
   - The Creek11 outlet (17036.5) follows the tide. Ours matches MIKE+ there to 0.00 m.
   - The MIKE+ setup has only the two Tapi weirs (`mrm_Weir` = 2). There are no culverts, gates
     or bridges in `mrm_*`, and nothing on Creek5 or Creek11.
   - No defect.

Not repeated (already shown not to help): section-n everywhere, upwind face, series links,
Froude cap.

Also tried, not adopted: a centred face level, h_f = (H_up + H_dn)/2 instead of max. The
time-mean is unchanged at 0.154. Creek5 improves (0.261) but Creek11 and Creek2 get worse (0.238
and 0.268). This is a choice of scheme, not a defect, so the engine keeps `max`.

## Remaining difference (model structure, not a defect)

After the fix, Creek5 is too **high** early in the event (+0.44 to +0.58 m in hours 1 to 5, then
+0.2 m). Our inflow through the fixed-level upstream boundary is about 20 m3/s larger than
MIKE+'s (hour 1: 103 against 81 m3/s, uniformly along the reach). At the boundary section, MIKE+'s
own state is near-critical: A = 28.7 m2, W = 32 m, Q = 80.5 m3/s, Fr = 0.95, lined n = 0.012.
In that regime the inflow is set by inertia and critical control rather than by friction. MIKE+
runs "FullyDynamicHighOrder" with its Froude-dependent reduction of the convective terms, and its
Q-point areas are averages of the h-point areas. FloodAstra+ uses local inertial momentum with
upwind advection, which is zero-gradient at a boundary donor, and evaluates the face at the max
level.

The other residuals are local transcritical controls: the Creek11 sill at 15281.6 (-1.0 m) and the
pools at 9908 and 10400. MIKE+'s classic bottom slot also lets an h-point sit at its bed level and
keep passing water. These are differences in model structure at near-critical and sill sections.
Changing the roughness would only hide them.

## Engine change on this branch

- `src/floodastra/physics/network1d.py`: `SectionTable.from_processed(..., above_top="walls")`,
  the vertical-wall continuation above the processed top. `"linear"` gives the R1.0 behaviour.
- `tests/analytic/test_network1d.py::test_from_processed_continues_with_vertical_walls_above_top`:
  an analytic trapezoid cut at its bank top. The test checks W, A, R and K above the top against
  the closed form, and that ∫W dh equals ΔA. It also shows that the legacy option widens the
  section by more than 10 % and over-stores by more than 5 %. It fails on R1.0 and passes here.
- Full suite: 216 passed, 1 skipped (CuPy).
