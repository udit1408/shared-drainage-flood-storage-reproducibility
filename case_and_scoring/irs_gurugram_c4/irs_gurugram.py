"""IRS indices for Gurugram on the case mesh with true cell areas (threshold 0.05 m).

Keys as irs_surat/derived/irs_surat_R1.2.json (accommodation = designated west wetlands, donor = built-up,
non-designated = cropland + vegetated + bare), plus Gurugram-specific keys:
  - roads (own exposure class): road_relief_*;
  - secondary receivers: accommodation_ponds_*, accommodation_parks_*, accommodation_all_receivers_*;
  - by jurisdiction: the same indices restricted to cells inside / outside the MCG limit.
Classes, cell areas and the element map are read from each run folder (written by run_case.py).

    python case/irs_gurugram.py --release R1.3 [--event 133mm12h] [--tag _x] [--extra name=folder,...]
"""

from __future__ import annotations

import _engine  # noqa: F401

import argparse
import json
from pathlib import Path

import numpy as np

from floodastra.outputs.accounting import compare_fields

REPO = Path(__file__).resolve().parents[1]
RUNS = REPO / "derived/floodastra_runs"
THR = 0.05
N_CLASSES = 9
ND = [3, 4, 5]


def indices(c: dict) -> dict:
    def km2(x):
        return float(x / 1e6)

    na, nv = c["net_area_change_m2"], c["net_volume_change_m3"]
    ga, gv = c["gross_newly_flooded_area_m2"], c["gross_volume_increase_m3"]
    return {
        "donor_relief_area_km2": km2(-na[2]), "donor_relief_volume_mm3": km2(-nv[2]),
        "accommodation_area_km2": km2(na[0]), "accommodation_volume_mm3": km2(nv[0]),
        "net_nondesignated_relief_area_km2": km2(-na[ND].sum()), "net_nondesignated_relief_volume_mm3": km2(-nv[ND].sum()),
        "gross_unintended_area_km2": km2(ga[ND].sum()), "gross_unintended_volume_mm3": km2(gv[ND].sum()),
        "road_relief_area_km2": km2(-na[6]), "road_relief_volume_mm3": km2(-nv[6]),
        "road_gross_newly_flooded_area_km2": km2(ga[6]),
        "accommodation_ponds_area_km2": km2(na[7]), "accommodation_ponds_volume_mm3": km2(nv[7]),
        "accommodation_parks_area_km2": km2(na[8]), "accommodation_parks_volume_mm3": km2(nv[8]),
        "accommodation_all_receivers_area_km2": km2(na[[0, 7, 8]].sum()),
        "accommodation_all_receivers_volume_mm3": km2(nv[[0, 7, 8]].sum()),
        "water_bodies_net_volume_change_mm3": km2(nv[1]),
    }


def load(folder: str):
    run = RUNS / folder
    return (np.load(run / "max_depth.npz")["max_depth"].astype(np.float64), np.load(run / "classes.npy"),
            np.load(run / "cell_area.npy"), np.load(run / "jurisdiction.npy"), np.load(run / "element_map.npy"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--release", default="R1.3")
    ap.add_argument("--event", default="107mm3h")
    ap.add_argument("--tag", default="")
    ap.add_argument("--extra", default="", help="name=run_folder[,name=run_folder]: more runs scored against B")
    ap.add_argument("--label", default="")
    a = ap.parse_args()
    ev = "" if a.event == "107mm3h" else f"_{a.event}"
    folders = {s: f"gurugram_{s}_{a.release}{ev}{a.tag}" for s in ("B", "S2", "S3")}
    folders.update(dict(kv.split("=") for kv in a.extra.split(",") if kv))
    base, cls, area, juris, emap = load(folders["B"])
    res = {"label": a.label or f"gurugram_{a.release}{ev}{a.tag}", "threshold_m": THR, "runs": folders,
           "domain_area_km2": float(area[cls >= 0].sum() / 1e6),
           "class_area_km2": {int(k): float(area[cls == k].sum() / 1e6) for k in range(N_CLASSES)},
           "irs": {}, "irs_by_jurisdiction": {}}
    for name, folder in folders.items():
        if name == "B" or not (RUNS / folder / "max_depth.npz").exists():
            continue
        h, c2, _a, _j, em2 = load(folder)
        if not np.array_equal(em2, emap):
            raise SystemExit(f"{folder}: cell set differs from B")
        res["irs"][name] = indices(compare_fields(h, base, cls, area, N_CLASSES, THR))
        res["irs_by_jurisdiction"][name] = {
            j: indices(compare_fields(h, base, np.where(juris == k, cls, -1), area, N_CLASSES, THR))
            for k, j in ((0, "MCG"), (1, "outside_MCG"))}
    out = REPO / f"derived/irs_{res['label']}.json"
    out.write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
