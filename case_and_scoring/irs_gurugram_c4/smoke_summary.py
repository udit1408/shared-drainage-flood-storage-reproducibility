"""Collect smoke-test runs and estimate full-event step counts and wall times.

    python case/smoke_summary.py   # -> derived/smoke_gurugram_R1.3.json

Step count estimate: the stable dt (CFL 0.65, x 0.9 as in run_case) of the case B topology evaluated on
the production v2_final depth/velocity snapshots (15 min), with depth clipped to 1.5-3 m and velocity to
5-10 m/s (the production field has spikes to 212 m and 2,531 m/s). Production terrain differs from v73,
so this is an order-of-magnitude estimate.
"""

from __future__ import annotations

import _engine  # noqa: F401

import json
from dataclasses import replace

import numpy as np

from floodastra.core.triangular_backend import TriangularSurfaceState, stable_triangular_timestep_s

import gurugram_case as gc

SURAT = {"cells": 1.66e6, "mac_min_14h": 21.0, "dgx_min_14h": 50.0}


def main() -> None:
    runs = {}
    for p in sorted((gc.DER / "floodastra_runs").glob("*smoke*")):
        s = json.loads((p / "summary.json").read_text())
        L = s["ledger_m3"]
        runs[p.name] = {"backend": s["backend"], "scenario": s["scenario"], "steps": s["steps"],
                        "simulated_s": s["simulated_s"], "ms_per_step": s["ms_per_step"], "mean_dt_s": s["mean_dt_s"],
                        "steps_per_s": 1e3 / s["ms_per_step"], "cells": s["cells"],
                        "mass_residual_rel": L["mass_residual_rel"], "rain_m3": L["rain_m3"],
                        "external_inflow_m3": L["external_inflow_m3"], "boundary_net_m3": L["boundary_net_m3"],
                        "infiltration_m3": L["infiltration_m3"], "surface_volume_m3": L["surface_volume_m3"],
                        "engine": s["engine"]}
    c = gc.build("B")
    topo = replace(c.topology_host, spatial_order=2)
    o = np.load(gc.INP / "production/gpu_triangular_alpha_outputs.npz")
    D, V = o["depth_snapshots_m"], o["velocity_snapshots_mps"]
    est = {}
    for hc, uc in ((1.5, 5.0), (3.0, 10.0)):
        dts = []
        for k in range(D.shape[0]):
            h = np.minimum(D[k][c.cell_orig], hc).astype(np.float32)
            u = np.minimum(V[k][c.cell_orig], uc).astype(np.float32)
            st = TriangularSurfaceState(h_m=h, hu_m2ps=h * u, hv_m2ps=np.zeros_like(h))
            dts.append(min(stable_triangular_timestep_s(topo, st, cfl=0.65) * 0.9, 5.0))
        dts = np.array(dts)
        steps6 = float(np.sum(900.0 / dts[1:]))
        est[f"h<={hc}m_u<={uc}mps"] = {"dt_s_per_15min": dts.tolist(), "steps_6h": steps6,
                                       "steps_12h_approx": 2.0 * steps6}
    mlx = [r for r in runs.values() if r["backend"] == "mlx"]
    ms_mac = float(np.mean([r["ms_per_step"] for r in mlx])) if mlx else float("nan")
    lo = min(e["steps_6h"] for e in est.values())
    hi = max(e["steps_6h"] for e in est.values())
    ratio = SURAT["dgx_min_14h"] / SURAT["mac_min_14h"]
    wall = {"mac_ms_per_step_measured_gpu_shared": ms_mac,
            "mac_min_6h": [lo * ms_mac / 6e4, hi * ms_mac / 6e4],
            "mac_min_12h": [2 * lo * ms_mac / 6e4, 2 * hi * ms_mac / 6e4],
            "dgx_min_6h_by_surat_ratio": [lo * ms_mac / 6e4 * ratio, hi * ms_mac / 6e4 * ratio],
            "dgx_min_12h_by_surat_ratio": [2 * lo * ms_mac / 6e4 * ratio, 2 * hi * ms_mac / 6e4 * ratio],
            "basis": f"Surat {SURAT}: DGX/Mac wall ratio {ratio:.2f}; Mac ms/step measured with the Mac GPU shared "
                     "with the Surat queue (upper bound for an idle GPU)"}
    out = {"runs": runs, "dt_estimate": est, "wall_estimate": wall}
    (gc.DER / "smoke_gurugram_R1.3.json").write_text(json.dumps(out, indent=1, default=float))
    print(json.dumps({"runs": {k: {kk: v[kk] for kk in ("steps", "simulated_s", "ms_per_step", "mean_dt_s",
                                                         "mass_residual_rel")} for k, v in runs.items()},
                      "steps_6h": [lo, hi], "wall": wall}, indent=1, default=float))


if __name__ == "__main__":
    main()
