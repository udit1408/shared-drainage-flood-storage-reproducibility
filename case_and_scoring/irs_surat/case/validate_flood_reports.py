"""Score maximum-depth maps against the geolocated flood reports (validation package from the
NAS, 2025_2026_validation_points). Same rule for every model: a report is matched when at least one
wet cell (depth > WET) whose centroid lies within the saved buffer radius has the report's
observed severity class (Less <= 0.50 m < Moderately <= 1.20 m < Very).

    python validate_flood_reports.py --year 2026 --floodastra <run_folder> [--mike-map]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import shapefile

import surat_case as sc
from floodastra.io.mike_mesh import read_mike_mesh

PKG = sc.LAB / "nas_intake/data/model_setup/2025_2026_validation_points"
WET = 0.005  # MIKE+ drying depth


def severity(d: np.ndarray) -> np.ndarray:
    return np.select([d <= WET, d <= 0.5, d <= 1.2], ["", "Less Severe", "Moderately Severe"], "Very Severe")


def points(year: str) -> pd.DataFrame:
    r = shapefile.Reader(str(PKG / f"{year}/validation_points/validation_points_{year}.shp"))
    f = [x[0] for x in r.fields[1:]]
    df = pd.DataFrame([dict(zip(f, rec)) for rec in r.records()])
    xy = np.array([s.points[0] for s in r.shapes()])
    df["x"], df["y"] = xy[:, 0], xy[:, 1]
    return df


def score(df: pd.DataFrame, cx: np.ndarray, cy: np.ndarray, cls: np.ndarray) -> np.ndarray:
    out = []
    for p in df.itertuples():
        r = p.buf_m
        near = np.flatnonzero((np.abs(cx - p.x) <= r) & (np.abs(cy - p.y) <= r))
        near = near[np.hypot(cx[near] - p.x, cy[near] - p.y) <= r]
        out.append(bool(np.any(cls[near] == p.obs_class)))
    return np.array(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--year", default="2026")
    ap.add_argument("--floodastra", default="")
    ap.add_argument("--mike-map", action="store_true", help="also score the MIKE+ map in the package (check of this script)")
    a = ap.parse_args()
    df = points(a.year)
    res = {"saved_mikeplus_match": df["match"].to_numpy(bool)}
    if a.mike_map:
        name = "flood_map_2026_event_max" if a.year == "2026" else "basecase_2025_max_200m2_severity"
        r = shapefile.Reader(str(PKG / f"{a.year}/model_map/{name}.shp"))
        fld = [x[0] for x in r.fields[1:]]
        dcol = fld.index("Maximum_wa") if "Maximum_wa" in fld else 0
        bb = np.array([s.bbox for s in r.iterShapes()])
        cxm, cym = 0.5 * (bb[:, 0] + bb[:, 2]), 0.5 * (bb[:, 1] + bb[:, 3])
        dep = np.array([rec[dcol] for rec in r.iterRecords()], dtype=float)
        res["mikeplus_map_this_script"] = score(df, cxm, cym, severity(dep))
    if a.floodastra:
        run = Path(a.floodastra)
        d = np.load(run / "max_depth.npz")["max_depth"][np.load(run / "element_map.npy")]
        mesh = read_mike_mesh(sc.S2DIR / "creek_model_redesign_Flooding/creek_model_redesign.mesh")
        c = mesh.cell_centroids_xy
        res["floodastra"] = score(df, c[:, 0], c[:, 1], severity(d))
    out = pd.DataFrame(res)
    out.insert(0, "obs_class", df["obs_class"]); out.insert(1, "is_proxy", df["is_proxy"]); out.insert(2, "buf_m", df["buf_m"])
    print(f"{a.year}: {len(df)} reports")
    for k in res:
        print(f"  {k:28s} {int(out[k].sum()):3d}/{len(df)} = {out[k].mean():.1%}")
    for k in [k for k in res if k != "saved_mikeplus_match"]:
        print(f"  by class ({k}):", out.groupby("obs_class")[k].agg(["sum", "count"]).to_dict("index"))
    tag = Path(a.floodastra).name if a.floodastra else "mike"
    out.to_csv(sc.LAB / f"irs_surat/derived/observations/flood_report_validation_{a.year}_{tag}.csv", index=False)


if __name__ == "__main__":
    main()
