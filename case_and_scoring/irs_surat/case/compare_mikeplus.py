"""Compare a FloodAstra+ Surat run with MIKE+ (same mesh, element by element).

    python compare_mikeplus.py S3 [--backend mlx]

Metrics (experiment plan, tolerance tiers):
  * maximum depth: CSI (wet >= 0.05 m), bias / RMSE / MAE on cells wet in both, share within 0.10 m
  * hourly 2D volume (simultaneous) vs MIKE+ overland output
  * 1D water levels at all h-points, hourly
Results are written to derived/floodastra_runs/<scenario>_<backend>/comparison.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

import surat_case as sc
from floodastra.io.mike_mesh import read_mike_mesh

RUNS = Path(__file__).resolve().parents[1] / "derived/floodastra_runs"


def tri_area(nodes, tris):
    p = nodes[tris]
    return 0.5 * np.abs((p[:, 1, 0] - p[:, 0, 0]) * (p[:, 2, 1] - p[:, 0, 1]) - (p[:, 2, 0] - p[:, 0, 0]) * (p[:, 1, 1] - p[:, 0, 1]))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("scenario", choices=["S2", "S3"])
    ap.add_argument("--backend", default="mlx")
    ap.add_argument("--release", default="", help="R1.0 -> runs surat_<scenario>_R1.0")
    a = ap.parse_args()
    run = RUNS / (f"surat_{a.scenario}_{a.release}" if a.release else f"{a.scenario}_{a.backend}")
    case = sc.build(a.scenario)
    mp = case.element_map
    mesh = read_mike_mesh(sc.S2DIR / "creek_model_redesign_Flooding/creek_model_redesign.mesh")
    area = tri_area(mesh.nodes_xy, mesh.triangles)
    mk = np.load(sc.EXP / f"results2d/basecase_HYD_2026r_200m2_RT_{a.scenario}_TSBaseDefault_2D_Flood_statistics.npz")
    mk_max = mk["Maximum_water_depth"].astype(np.float64)
    ours_max = np.load(run / "max_depth.npz")["max_depth"].astype(np.float64)[mp]
    thr = 0.05
    wo, wm = ours_max >= thr, mk_max >= thr
    hits, misses, false = np.sum(area * (wo & wm)), np.sum(area * (~wo & wm)), np.sum(area * (wo & ~wm))
    both = wo & wm
    d = ours_max[both] - mk_max[both]
    w = area[both] / area[both].sum()
    out = {
        "scenario": a.scenario,
        "max_depth": {
            "csi": float(hits / (hits + misses + false)),
            "hit_rate": float(hits / (hits + misses)), "false_alarm_ratio": float(false / (hits + false)),
            "bias_m": float(np.sum(w * d)), "rmse_m": float(np.sqrt(np.sum(w * d * d))), "mae_m": float(np.sum(w * np.abs(d))),
            "share_within_0p10m": float(np.sum(w * (np.abs(d) <= 0.10))),
            "flooded_area_km2": {"floodastra": float(np.sum(area * wo) / 1e6), "mikeplus": float(np.sum(area * wm) / 1e6)},
            "depth_volume_index_mm3": {"floodastra": float(np.sum(area * ours_max) / 1e6), "mikeplus": float(np.sum(area * mk_max) / 1e6)},
        },
    }
    mk_h = np.load(sc.EXP / f"results2d/{a.scenario}_hourly_depth.npz")["depth"]
    ours_h = np.load(run / "hourly_depth.npz")
    vol = []
    for k in sorted(ours_h.files):
        hr = int(k[1:])
        if hr < mk_h.shape[0]:
            vol.append((hr, float(np.sum(ours_h[k].astype(np.float64)[mp] * area) / 1e6), float(np.sum(mk_h[hr] * area) / 1e6)))
    out["hourly_volume_mm3"] = [{"hour": h, "floodastra": o, "mikeplus": m} for h, o, m in vol]
    # 1D levels at the end of the run
    net, _, hp, _, _ = sc.build_network(a.scenario)
    lv = np.load(run / "net_level_final.npy")
    df = pd.read_csv(sc.EXP / f"network_{a.scenario}/results_timeseries.csv.gz", index_col=0)
    hours = int(json.loads((run / "summary.json").read_text())["hours"])
    row = df.iloc[min(hours, len(df) - 1)]
    errs = []
    for (r, c), i in hp.items():
        for col in (f"WaterLevel:{r}:{c}", f"WaterLevel:{r}:{c:g}"):
            if col in df.columns:
                errs.append((r, float(lv[i] - row[col])))
                break
    e = pd.DataFrame(errs, columns=["reach", "err"])
    out["level_1d_end"] = {"n": int(len(e)), "mae_m": float(e.err.abs().mean()), "bias_m": float(e.err.mean()),
                           "by_reach_mae_m": e.groupby("reach").err.apply(lambda s: float(s.abs().mean())).round(3).to_dict()}
    (run / "comparison.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
