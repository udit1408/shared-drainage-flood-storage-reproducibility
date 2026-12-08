"""Rotterdam (Schieland) X-ROT case preparation (6 Nov 2026, Claude lab_research): static.npz, polder/pump layers,
initial levels and the arm-A storage variant, on a 20 m RD New grid, heights in m NAP.

    PYTHONPATH=case python case/prepare_rotterdam.py            # writes derived/rotterdam/

A dedicated preparation (not case/prepare.py): Rotterdam is a pumped polder system and has none of the OSM / receiver
inputs of the generic global-tier pipeline. Rules (all fixed here, before any run):
- Grid: RD New (EPSG:28992), 20 m, x 88,000-105,000, y 433,880-447,000 (the east edge is the AHN4 download edge).
- Domain: the HHSK (Schieland en de Krimpenerwaard) peilgebieden of the provincial Water_leggers layer 0 that lie
  >= 95 % inside the AHN4 download box; a cell is in the domain when its centre lies in one of them. The domain is
  ringed by dikes, so its perimeter is closed (no inflow, no outflow); water leaves only through the pumps.
- Terrain: AHN4 DTM 5 m, mean of the valid 5 m pixels in each 20 m cell (case/terrain.py "ahn4"). Cells without AHN4
  data that are water (BGT waterdeel, current objects, >= 50 % of the cell, or AHN4-empty with >= 25 %) get
  bed = target level - WATER_DEPTH_M (1.5 m in the boezem, 1.0 m in polder water); other empty cells (under buildings)
  take the nearest valid ground value.
- Target level per peilgebied: VastPeil, else the mean of BovenPeil and OnderPeil (m NAP). Boezem = peilgebieden with
  target level in [-1.3, 0.0] m NAP (Schieland boezem -0.43, Rotte -1.2/-0.9; kept when >= 50 % in the box, clipped);
  all others are polders. The Schieland boezem canals are mostly not peilgebieden: BGT water in the holes of the
  polder mosaic joins the domain as boezem at -0.43 m NAP.
- Classes: water 1, WorldCover built-up majority 2, cropland 3, tree/shrub/grass/wetland 4, bare 5. Manning n by
  WorldCover class (defaults), water 0.035.
- Embankments (kades), added 7 Nov 2026 after the first CPU test drained the boezem into the polders: a 20 m mean
  smooths away the narrow kades between a high water body and lower land. A cell is a bank cell when one of its 8
  neighbours is water of a different, higher-level zone (a peilgebied, or the boezem holes as one zone) and the cell is
  not water of that zone. Bank ground = the highest of: its 20 m mean, the highest valid AHN4 5 m pixel in the cell
  (the crest, Resampling.max), and, only where both are still lower, that higher water level + BANK_FREEBOARD_M
  (declared; counted separately).
- People: CBS 100 m grid 2025 (aantal_inwoners; suppressed values < 0 set to 0), each 100 m square spread evenly over
  its 25 cells.
"""

from __future__ import annotations

import json
import sqlite3
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import CLASS_NAMES, Grid, derived, inputs, load_city  # noqa: E402
import terrain as ter  # noqa: E402

WATER_DEPTH_M = {"boezem": 1.5, "polder": 1.0}
BOEZEM_RANGE_M = (-1.3, 0.0)
IN_BOX_SHARE = 0.95
BOEZEM_IN_BOX_SHARE = 0.5          # boezem canals (e.g. the Rotte) run out of the box: kept, clipped at the box edge
BOEZEM_LEVEL_M = -0.43             # Schieland boezem level (the -0.43 m NAP peilgebieden of layer 0)


def target_level(p: dict) -> float:
    if p.get("VastPeil") is not None:
        return float(p["VastPeil"])
    if p.get("BovenPeil") is not None and p.get("OnderPeil") is not None:
        return 0.5 * (float(p["BovenPeil"]) + float(p["OnderPeil"]))
    return float("nan")


def peilgebieden(c: dict, box):
    from shapely.geometry import shape
    d = json.loads((inputs(c, "peilgebieden") / "zh_water_leggers_layer0_off0.geojson").read_text())
    keep = []
    for f in d["features"]:
        p = f["properties"]
        if p.get("Waterschap") != "HHSK":
            continue
        geo = shape(f["geometry"])
        lvl = target_level(p)
        if geo.area <= 0 or not np.isfinite(lvl):
            continue
        is_boezem = BOEZEM_RANGE_M[0] <= lvl <= BOEZEM_RANGE_M[1]
        share = geo.intersection(box).area / geo.area
        if share < (BOEZEM_IN_BOX_SHARE if is_boezem else IN_BOX_SHARE):
            continue
        keep.append({"geom": geo.intersection(box), "code": p.get("Code"), "name": p.get("PeilbesluitNaam"),
                     "level": lvl, "boezem": is_boezem})
    return keep


def water_fraction(c: dict, g: Grid) -> np.ndarray:
    """Share of each cell covered by current BGT waterdeel polygons (rasterised on a 5 m sub-grid)."""
    import rasterio.features
    from rasterio.transform import from_origin
    from shapely.geometry import shape
    f = int(round(g.cell / 5.0))
    fine = np.zeros((g.ny * f, g.nx * f), np.uint8)
    tr = from_origin(g.x0, g.y1, g.cell / f, g.cell / f)
    for p in sorted((inputs(c, "projects_2026-11") / "pdok_bgt_waterdeel").glob("bgt_waterdeel_*.geojson")):
        d = json.loads(p.read_text())
        geoms = [shape(x["geometry"]) for x in d["features"]
                 if x["properties"].get("eind_registratie") is None and x["geometry"] is not None]
        if geoms:
            b = geoms[0].bounds
            if b[0] < 1000:                     # guard: the files must be RD New metres, not lon/lat
                raise SystemExit(f"{p.name}: geometry is not in RD New")
            rasterio.features.rasterize(geoms, out=fine, transform=tr, default_value=1, merge_alg=rasterio.enums.MergeAlg.replace)
    return fine.reshape(g.ny, f, g.nx, f).mean(axis=(1, 3))


def people_cbs(c: dict, g: Grid, scratch: Path) -> np.ndarray:
    gp = next(scratch.glob("*.gpkg"))
    con = sqlite3.connect(gp)
    out = np.zeros((g.ny, g.nx))
    x1, y0 = g.x0 + g.nx * g.cell, g.y1 - g.ny * g.cell
    for code, n in con.execute("select crs28992res100m, aantal_inwoners from cbs_vk100_2025"):
        # code E0880N4420 style: lower-left corner in hectometres (crs28992res100m)
        try:
            e = int(code[1:5]) * 100 if code[0] == "E" else None
            nn = int(code[6:10]) * 100
        except (TypeError, ValueError):
            continue
        if e is None or n is None or n <= 0 or e < g.x0 or e >= x1 or nn < y0 or nn >= g.y1:
            continue
        r0 = int((g.y1 - (nn + 100)) / g.cell)
        c0 = int((e - g.x0) / g.cell)
        k = int(round(100 / g.cell))
        out[max(r0, 0):r0 + k, max(c0, 0):c0 + k] += float(n) / (k * k)
    return out


BANK_FREEBOARD_M = 0.30


def load_dem_max(c: dict, g: Grid) -> np.ndarray:
    """Highest valid AHN4 5 m pixel in each grid cell (the embankment crest), NaN where no AHN4 data."""
    import rasterio
    from rasterio.warp import Resampling, reproject
    out = np.full((g.ny, g.nx), np.nan, np.float32)
    for t in c["dem_tiles"]:
        with rasterio.open(ter._dem_path(c, t)) as src:
            tmp = np.full((g.ny, g.nx), np.nan, np.float32)
            reproject(rasterio.band(src, 1), tmp, dst_transform=g.transform, dst_crs=f"EPSG:{g.crs}",
                      resampling=Resampling.max, dst_nodata=np.nan)
            out = np.where(np.isnan(out), tmp, out)
    return out


def banks(z_bed, water, zone, target, dom, zmax):
    """Raise bank cells (see the module rules) and return (new bed, report)."""
    from scipy import ndimage
    hw = np.where(water & dom, np.nan_to_num(target, nan=-99.0), -99.0)
    hi = np.full(z_bed.shape, -99.0)
    hwp = np.pad(hw, 1, constant_values=-99.0)
    zp = np.pad(zone, 1, constant_values=-(10 ** 9))
    ny, nx = z_bed.shape
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dy == 0 and dx == 0:
                continue
            sh = hwp[1 + dy:1 + dy + ny, 1 + dx:1 + dx + nx]
            zs = zp[1 + dy:1 + dy + ny, 1 + dx:1 + dx + nx]
            hi = np.where((zs != zone) & (sh > hi), sh, hi)      # highest neighbouring water of another zone
    bank = dom & (hi > -98.0) & (hi > np.nan_to_num(target, nan=-99.0)) & ~(water & (hi <= target))
    z = z_bed.copy()
    low0 = bank & (z < hi)
    zc = np.where(np.isfinite(zmax), np.maximum(z, zmax), z)
    z = np.where(bank, zc, z)
    low1 = bank & (z < hi + BANK_FREEBOARD_M)
    z = np.where(low1, hi + BANK_FREEBOARD_M, z)
    rep = {"bank_cells": int(bank.sum()), "below_neighbour_water_before": int(low0.sum()),
           "raised_to_ahn4_crest": int((bank & (zc > z_bed)).sum()),
           "raised_to_level_plus_freeboard": int(low1.sum()), "freeboard_m": BANK_FREEBOARD_M}
    return z, rep


def main():
    t0 = time.time()
    import rasterio.features
    from scipy import ndimage
    from shapely.geometry import box as sbox
    c = load_city("rotterdam")
    gx = c["grid_rd"]
    g = Grid(c["crs"], gx["x0"], gx["y1"], c["cell_m"], int(round((gx["x1"] - gx["x0"]) / c["cell_m"])),
             int(round((gx["y1"] - gx["y0"]) / c["cell_m"])))
    out = derived(c)
    rep = {"city": "rotterdam", "grid": g.to_dict(), "datum": "m NAP", "rules": __doc__.split("\n\n")[2]}
    pg = peilgebieden(c, sbox(*c["ahn4_box_rd"]))
    shapes = [(p["geom"], k + 1) for k, p in enumerate(pg)]
    pid = rasterio.features.rasterize(shapes, out_shape=(g.ny, g.nx), transform=g.transform, fill=0, dtype="int32")
    dom = pid > 0
    lvl_by = np.array([np.nan] + [p["level"] for p in pg])
    boz_by = np.array([False] + [p["boezem"] for p in pg])
    target = lvl_by[pid]
    boezem = boz_by[pid] & dom
    rep["peilgebieden"] = {"kept": len(pg), "boezem": int(sum(p["boezem"] for p in pg)),
                           "domain_km2": float(dom.sum() * g.cell ** 2 / 1e6), "pixels": int(dom.sum()),
                           "triangles": int(2 * dom.sum())}
    print(rep["peilgebieden"], f"t={time.time()-t0:.0f}s", flush=True)

    z = ter.load_dem(c, g)
    wf = water_fraction(c, g)
    print(f"terrain + water t={time.time()-t0:.0f}s", flush=True)
    wet = (wf >= 0.5) | (~np.isfinite(z) & (wf >= 0.25))
    # boezem canals that are not peilgebieden: BGT water in the holes of the polder mosaic joins the domain as boezem
    holes = ndimage.binary_fill_holes(dom) & ~dom
    extra = holes & wet
    dom = dom | extra
    boezem = boezem | extra
    target = np.where(extra, BOEZEM_LEVEL_M, target)
    rep["peilgebieden"].update({"boezem_water_from_holes_cells": int(extra.sum()), "holes_not_water_cells": int((holes & ~wet).sum()),
                                "domain_km2": float(dom.sum() * g.cell ** 2 / 1e6), "pixels": int(dom.sum()),
                                "triangles": int(2 * dom.sum())})
    water = dom & wet
    depth = np.where(boezem, WATER_DEPTH_M["boezem"], WATER_DEPTH_M["polder"])
    z_bed = z.copy()
    z_bed[water] = (target - depth)[water]
    hole = dom & ~np.isfinite(z_bed)
    if hole.any():
        idx = ndimage.distance_transform_edt(~np.isfinite(z_bed), return_distances=False, return_indices=True)
        z_bed[hole] = z_bed[idx[0][hole], idx[1][hole]]
    zone = np.where(extra, -1, pid).astype(np.int64)
    z_bed, rep_banks = banks(z_bed, water, zone, target, dom, load_dem_max(c, g))
    rep["banks"] = rep_banks
    print("banks", rep_banks, flush=True)
    rep["terrain"] = {"ahn4_valid_share_in_domain": float(np.isfinite(z[dom]).mean()),
                      "water_cells": int(water.sum()), "water_km2": float(water.sum() * g.cell ** 2 / 1e6),
                      "boezem_water_cells": int((water & boezem).sum()),
                      "filled_from_nearest_ground": int(hole.sum()),
                      "bed_p1_p50_p99_m_nap": [float(np.nanpercentile(z_bed[dom], q)) for q in (1, 50, 99)],
                      "water_depth_rule_m": WATER_DEPTH_M}

    wc_counts, major = ter.load_worldcover(c, g)
    cls = np.full((g.ny, g.nx), 4, np.int16)
    cls[major == 50] = 2
    cls[major == 40] = 3
    cls[major == 60] = 5
    cls[water] = 1
    manning = np.vectorize(lambda k: c["manning_by_wc"].get(int(k), c["manning_by_wc"].get(str(int(k)), 0.04)))(major)
    manning = np.where(water, c["channel_n"], manning).astype(np.float32)
    people = people_cbs(c, g, Path(__file__).resolve().parents[1] / c["cbs_gpkg_dir"])   # relative to irs_global/
    rep["classes_km2"] = {CLASS_NAMES[k]: float(((cls == k) & dom).sum() * g.cell ** 2 / 1e6) for k in CLASS_NAMES}
    rep["people_domain"] = float(people[dom].sum())
    zeros_b = np.zeros((g.ny, g.nx), bool)
    zeros_f = np.zeros((g.ny, g.nx), np.float32)
    np.savez_compressed(out / "static.npz", z_dem=np.nan_to_num(z, nan=-99.0).astype(np.float32), z_dtm=z_bed.astype(np.float32),
                        z_bed=np.where(dom, z_bed, 0.0).astype(np.float32), z_filled=z_bed.astype(np.float32), major=major,
                        wc_counts=wc_counts, valid=dom, bwater=zeros_b, channel=water, ctype=zeros_f.astype(np.int8),
                        urban_channel=zeros_b, dyke=zeros_b, domain=dom, core=dom, extent=dom, hand=zeros_f,
                        acc_km2=zeros_f, receiver=zeros_b, cls=cls, manning=manning, people=people.astype(np.float32),
                        bcount=zeros_f, barea=zeros_f, recon_cells=zeros_b, recon_inv=np.full((g.ny, g.nx), np.nan, np.float32),
                        polder_id=pid, target_level=np.nan_to_num(target, nan=0.0).astype(np.float32), boezem=boezem,
                        grid=json.dumps(g.to_dict()))
    np.save(out / "init_level.npy", np.where(dom, target, np.nan).astype(np.float32))
    json.dump([{"id": k + 1, "code": p["code"], "name": p["name"], "level_m_nap": p["level"], "boezem": p["boezem"],
                "area_km2": p["geom"].area / 1e6} for k, p in enumerate(pg)], open(out / "peilgebieden.json", "w"), indent=1)
    rep["elapsed_s"] = round(time.time() - t0, 1)
    (out / "prepare.json").write_text(json.dumps(rep, indent=1, default=float))
    print(json.dumps(rep, indent=1, default=float)[:3000])


if __name__ == "__main__":
    main()
