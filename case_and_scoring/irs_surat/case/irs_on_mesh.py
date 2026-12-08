"""IRS metrics on the MIKE mesh with true element areas (fixes the 100 m2 raster assumption).

Land class per element = ESA/SMC receptor raster sampled at the element centroid
(UTM 43N -> WGS84). Domain = elements inside the SMC analysis extent (the elements
present in the replication shapefiles). Engine accounting (floodastra.outputs) gives
per-class areas/volumes; IRS definitions are applied here (paper side).

    python irs_on_mesh.py --mike            # MIKE+ B/S2/S3 maxima (shapefile B + dfsu S2/S3)
    python irs_on_mesh.py --floodastra mlx  # FloodAstra+ maxima from derived/floodastra_runs
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import rasterio
from pyproj import Transformer

import surat_case as sc
from floodastra.io.mike_mesh import read_mike_mesh
from floodastra.outputs.accounting import compare_fields

REP = sc.LAB / "nas_intake/extracted/replication/results_codes_figures_excel_readme_IRS_paper Surat"
TMP = sc.LAB / "irs_surat/derived/mike_exports/replication_index"   # B element index/values from the replication shapefile
NAMES = {1: "Designated wetland", 2: "Water bodies", 3: "Built-up", 4: "Cropland", 5: "Vegetated land",
         6: "Bare or sparsely vegetated land"}
THR = 0.05


def element_classes_and_area():
    mesh = read_mike_mesh(sc.S2DIR / "creek_model_redesign_Flooding/creek_model_redesign.mesh")
    p = mesh.nodes_xy[mesh.triangles]
    area = 0.5 * np.abs((p[:, 1, 0] - p[:, 0, 0]) * (p[:, 2, 1] - p[:, 0, 1]) - (p[:, 2, 0] - p[:, 0, 0]) * (p[:, 1, 1] - p[:, 0, 1]))
    cent = mesh.cell_centroids_xy
    lon, lat = Transformer.from_crs(32643, 4326, always_xy=True).transform(cent[:, 0], cent[:, 1])
    with rasterio.open(REP / "figure_4/data/ESA_SMC_detailed_risk_lulc_10m.tif") as src:
        rows, cols = rasterio.transform.rowcol(src.transform, lon, lat)
        rows, cols = np.asarray(rows), np.asarray(cols)
        band = src.read(1)
        ok = (rows >= 0) & (rows < band.shape[0]) & (cols >= 0) & (cols < band.shape[1])
        cls = np.full(area.shape, -1)
        cls[ok] = band[rows[ok], cols[ok]]
    smc = np.zeros(area.shape, dtype=bool)
    idx = np.load(TMP / "B_shp_idx.npy")
    smc[idx[idx >= 0]] = True
    classes = np.where(smc & np.isin(cls, list(NAMES)), cls - 1, -1)
    return classes, area


def irs(maxima: dict, classes, area) -> dict:
    out = {}
    for s in [k for k in maxima if k != "B"]:
        c = compare_fields(maxima[s], maxima["B"], classes, area, 6, THR)
        nd = [3, 4, 5]
        out[s] = {
            "donor_relief_area_km2": float(-c["net_area_change_m2"][2] / 1e6),
            "donor_relief_volume_mm3": float(-c["net_volume_change_m3"][2] / 1e6),
            "accommodation_area_km2": float(c["net_area_change_m2"][0] / 1e6),
            "accommodation_volume_mm3": float(c["net_volume_change_m3"][0] / 1e6),
            "net_nondesignated_relief_area_km2": float(-c["net_area_change_m2"][nd].sum() / 1e6),
            "net_nondesignated_relief_volume_mm3": float(-c["net_volume_change_m3"][nd].sum() / 1e6),
            "gross_unintended_area_km2": float(c["gross_newly_flooded_area_m2"][nd].sum() / 1e6),
            "gross_unintended_volume_mm3": float(c["gross_volume_increase_m3"][nd].sum() / 1e6),
        }
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mike", action="store_true")
    ap.add_argument("--floodastra", default=None)
    ap.add_argument("--tag", default="")
    ap.add_argument("--release", default="", help="R1.0 -> runs surat_<scenario>_R1.0")
    ap.add_argument("--extra", default="", help="name=run_folder[,name=run_folder]: more runs scored against B")
    ap.add_argument("--label", default="", help="output label (default from release)")
    a = ap.parse_args()
    classes, area = element_classes_and_area()
    if a.mike:
        b = np.full(area.shape, np.nan)
        idx = np.load(TMP / "B_shp_idx.npy"); val = np.load(TMP / "B_shp_val.npy")
        b[idx[idx >= 0]] = val[idx >= 0]
        maxima = {"B": np.nan_to_num(b)}
        for s in ("S2", "S3"):
            maxima[s] = np.load(sc.EXP / f"results2d/basecase_HYD_2026r_200m2_RT_{s}_TSBaseDefault_2D_Flood_statistics.npz")["Maximum_water_depth"]
        label = "mikeplus_true_area"
    else:
        maxima = {}
        for s in ("B", "S2", "S3"):
            run = sc.LAB / "irs_surat/derived/floodastra_runs" / (f"surat_{s}_{a.release}" if a.release else f"{s}_{a.floodastra}{a.tag}")
            case_map = np.load(run / "element_map.npy")
            m = np.load(run / "max_depth.npz")["max_depth"]
            maxima[s] = m[case_map]
        label = f"surat_{a.release}" if a.release else f"floodastra_{a.floodastra}{a.tag}_true_area"
        for kv in filter(None, a.extra.split(",")):
            name, folder = kv.split("=")
            run = sc.LAB / "irs_surat/derived/floodastra_runs" / folder
            maxima[name] = np.load(run / "max_depth.npz")["max_depth"][np.load(run / "element_map.npy")]
        label = a.label or label
    res = {"label": label, "domain_area_km2": float(area[classes >= 0].sum() / 1e6), "irs": irs(maxima, classes, area)}
    outp = sc.LAB / f"irs_surat/derived/irs_{label}.json"
    outp.write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
