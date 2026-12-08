"""Exposure behind the IRS indices: buildings and people in cells that each scenario newly floods or relieves.

    python irs_exposure.py --release R1.0 [--extra name=run_folder,...]

Buildings: Microsoft Global ML Building Footprints (2026-02 release), footprint centroid -> mesh element.
People: GHS-POP 2020, 100 m (JRC, R2023A), density at the element centroid x element area.
Flooded = maximum depth >= THR (as the IRS indices). Per receptor group (donor = built-up; non-designated =
cropland, vegetated, bare; designated wetland) and scenario vs B: buildings and people newly flooded,
relieved, and with deeper water (both flooded, depth increase >= THR).
"""

from __future__ import annotations

import argparse
import gzip
import json

import numpy as np
import pandas as pd
import rasterio
from matplotlib.tri import Triangulation
from pyproj import Transformer

import irs_on_mesh as im
import surat_case as sc
from floodastra.io.mike_mesh import read_mike_mesh

EXT = sc.LAB / "irs_surat/derived/external"
RUNS = sc.LAB / "irs_surat/derived/floodastra_runs"
GROUPS = {"designated wetland": [0], "donor (built-up)": [2], "non-designated": [3, 4, 5]}


def element_buildings(mesh) -> tuple[np.ndarray, np.ndarray]:
    """Building count and footprint area (m2) per mesh element."""
    to_utm = Transformer.from_crs(4326, 32643, always_xy=True)
    finder = Triangulation(mesh.nodes_xy[:, 0], mesh.nodes_xy[:, 1], mesh.triangles).get_trifinder()
    n_el = len(mesh.triangles)
    count, area = np.zeros(n_el), np.zeros(n_el)
    for f in sorted((EXT / "ms_buildings").glob("*.csv.gz")):
        cx, cy, fa = [], [], []
        with gzip.open(f, "rt") as fh:
            for line in fh:
                ring = np.asarray(json.loads(line)["geometry"]["coordinates"][0])
                x, y = to_utm.transform(ring[:, 0], ring[:, 1])
                cx.append(np.mean(x)); cy.append(np.mean(y))
                fa.append(0.5 * abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1))))
        el = finder(np.asarray(cx), np.asarray(cy))
        ok = el >= 0
        np.add.at(count, el[ok], 1.0)
        np.add.at(area, el[ok], np.asarray(fa)[ok])
    return count, area


def element_people(mesh, el_area: np.ndarray) -> np.ndarray:
    tif = next((EXT / "ghs_pop_2020/tile").glob("*.tif"))
    cent = mesh.cell_centroids_xy
    with rasterio.open(tif) as src:
        x, y = Transformer.from_crs(32643, src.crs, always_xy=True).transform(cent[:, 0], cent[:, 1])
        rows, cols = rasterio.transform.rowcol(src.transform, x, y)
        rows, cols = np.asarray(rows), np.asarray(cols)
        band = src.read(1).astype(float)
        cell_m2 = abs(src.transform.a * src.transform.e)
    ok = (rows >= 0) & (rows < band.shape[0]) & (cols >= 0) & (cols < band.shape[1])
    dens = np.zeros(len(cent))
    dens[ok] = np.clip(band[rows[ok], cols[ok]], 0, None) / cell_m2
    return dens * el_area


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--release", default="R1.0")
    ap.add_argument("--extra", default="", help="name=run_folder[,name=run_folder]: more runs scored against B")
    a = ap.parse_args()
    classes, area = im.element_classes_and_area()
    mesh = read_mike_mesh(sc.S2DIR / "creek_model_redesign_Flooding/creek_model_redesign.mesh")
    cache = EXT / "exposure_by_element.npz"
    if cache.exists():
        z = np.load(cache); bcount, barea, people = z["bcount"], z["barea"], z["people"]
    else:
        bcount, barea = element_buildings(mesh)
        people = element_people(mesh, area)
        np.savez_compressed(cache, bcount=bcount, barea=barea, people=people)
    runs = {s: f"surat_{s}_{a.release}" for s in ("B", "S2", "S3")}
    runs.update(dict(kv.split("=") for kv in a.extra.split(",") if kv))
    depth = {s: np.load(RUNS / r / "max_depth.npz")["max_depth"][np.load(RUNS / r / "element_map.npy")] for s, r in runs.items()}
    dom = classes >= 0
    rows = []
    for s in [k for k in depth if k != "B"]:
        b, m = depth["B"], depth[s]
        newly = (m >= im.THR) & (b < im.THR) & dom
        relieved = (b >= im.THR) & (m < im.THR) & dom
        deeper = (b >= im.THR) & (m - b >= im.THR) & dom
        for g, cls in GROUPS.items():
            sel = np.isin(classes, cls)
            rows.append(dict(scenario=s, group=g,
                             buildings_newly_flooded=int(bcount[newly & sel].sum()), buildings_relieved=int(bcount[relieved & sel].sum()),
                             buildings_deeper=int(bcount[deeper & sel].sum()),
                             people_newly_flooded=int(people[newly & sel].sum()), people_relieved=int(people[relieved & sel].sum()),
                             people_deeper=int(people[deeper & sel].sum())))
    df = pd.DataFrame(rows)
    flooded_b = (depth["B"] >= im.THR) & dom
    print(f"domain: {int(bcount[dom].sum())} buildings, {int(people[dom].sum())} people; "
          f"flooded in B: {int(bcount[flooded_b].sum())} buildings, {int(people[flooded_b].sum())} people")
    print(df.to_string(index=False))
    out = sc.LAB / f"irs_surat/derived/irs_exposure_{a.release}.csv"
    df.to_csv(out, index=False)


if __name__ == "__main__":
    main()
