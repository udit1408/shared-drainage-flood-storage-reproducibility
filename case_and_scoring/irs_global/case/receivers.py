"""Designated receiver and IRS receptor classes.

Generic rule (Surat analogue: the designated wetland):
- Candidate cells: non-built low land, WorldCover majority class mangroves (95) or herbaceous wetland (90) at any
  HAND, or grassland (30), bare/sparse (60), cropland (40) with HAND < hand_max_m; built-up share < 0.2.
- Patches (8-connected) of at least min_patch_m2 whose nearest cell lies within max_dist_m of a channel or boundary-
  river cell are the designated receiver.
Classes (Surat numbering): 0 designated receiver, 1 water/channel (WorldCover 80 majority, burned channels),
2 built-up (WorldCover 50 majority) = donor, 3 cropland (40), 4 vegetated (10, 20, 30, 90, 95, 100 not designated),
5 bare/sparse (60, 70).
"""

from __future__ import annotations

import numpy as np

from common import Grid
from terrain import wc_frac


def water_bodies(c: dict, g: Grid, osm: dict, domain, river):
    """Optional (city config receiver.water_bodies): OSM lakes / ponds / reservoirs >= water_body_min_m2 in the domain
    (not boundary rivers) as designated receivers, deepened like the low land (desilting / drawdown capacity; the DEM
    over a lake is its water surface at acquisition)."""
    from channels import _raster

    r = c["receiver"]
    types = set(r.get("water_body_types", ["lake", "pond", "reservoir"]))
    polys = [p for p in osm["polys"] if p["water"] in types and p["geom"].area >= r.get("water_body_min_m2", 2e4)]
    m = _raster([p["geom"] for p in polys], g, all_touched=False).astype(bool) & domain & ~river
    named = sorted({p["name"].split(" | ")[0] for p in polys if p["name"]})
    return m, {"water_bodies": len(polys), "named": named[:60], "cells": int(m.sum()),
               "area_km2": float(m.sum() * g.cell ** 2 / 1e6)}


def designated_mask(c: dict, g: Grid) -> tuple[np.ndarray, dict]:
    """receiver.mode = "designated" (default for the paper since 2026-10-26): receiver cells from official or
    published plan polygons/rasters listed in the city config, each with its citation. A polygon is in because a plan
    designates it, never because it improves a model match. Vector: any GeoJSON (CRS from the file, default WGS84),
    cells whose centre falls inside. Raster: pixels equal to `value`, majority of the 10 m sub-pixels per 30 m cell."""
    import json

    import rasterio
    import shapely
    from pyproj import Transformer
    from rasterio.transform import from_origin
    from rasterio.warp import Resampling, reproject

    from common import REPO
    from channels import _raster

    m = np.zeros((g.ny, g.nx), bool)
    rows = []
    for src in c["receiver"].get("designated", []):
        p = REPO / src["file"]
        if src.get("kind", "vector") == "raster":
            f = 3
            fine = np.zeros((g.ny * f, g.nx * f), np.float32)
            with rasterio.open(p) as r:
                reproject(rasterio.band(r, 1), fine, dst_transform=from_origin(g.x0, g.y1, g.cell / f, g.cell / f),
                          dst_crs=f"EPSG:{g.crs}", resampling=Resampling.nearest, dst_nodata=0)
            hit = (fine == src["value"]).reshape(g.ny, f, g.nx, f).mean(axis=(1, 3)) >= 0.5
        else:
            gj = json.loads(p.read_text())
            crs = (gj.get("crs") or {}).get("properties", {}).get("name", "EPSG:4326")
            crs = "EPSG:" + crs.split("::")[-1] if "::" in crs else crs
            t = Transformer.from_crs(crs, g.crs, always_xy=True)
            geoms = []
            for feat in gj["features"]:
                if src.get("names") and feat["properties"].get("name") not in src["names"]:
                    continue
                geom = shapely.geometry.shape(feat["geometry"])
                geoms.append(shapely.ops.transform(lambda x, y, z=None: t.transform(x, y), geom))
            hit = _raster(geoms, g, all_touched=False).astype(bool)
        m |= hit
        rows.append({"name": src["name"], "cells": int(hit.sum()), "area_km2": float(hit.sum() * g.cell ** 2 / 1e6),
                     "source": src["source"], "citation": src.get("citation", "")})
    return m, {"mode": "designated", "sources": rows, "area_km2": float(m.sum() * g.cell ** 2 / 1e6)}


def build(c: dict, g: Grid, major, wc_counts, hand, channel, river, domain, lakes=None, designated=None):
    from scipy import ndimage

    r = c["receiver"]
    wet = np.isin(major, [k for k in r["classes"] if k in (90, 95)])
    low = np.isin(major, [k for k in r["classes"] if k not in (90, 95)]) & (hand < r["hand_max_m"])
    cand = (wet | low) & (wc_frac(wc_counts, 50) < 0.2) & domain & ~channel
    lab, n = ndimage.label(cand, structure=np.ones((3, 3)))
    area = np.bincount(lab.ravel(), minlength=n + 1) * g.cell ** 2
    dist = ndimage.distance_transform_edt(~(channel | river)) * g.cell
    dmin = ndimage.minimum(dist, lab, index=np.arange(n + 1))
    ok = (area >= r["min_patch_m2"]) & (np.asarray(dmin) <= r["max_dist_m"])
    ok[0] = False
    if r.get("max_area_km2"):                     # variant: keep the patches nearest the channels up to an area cap
        order = [k for k in np.argsort(np.asarray(dmin)) if ok[k]]
        keep, tot = np.zeros_like(ok), 0.0
        for k in order:
            if tot + area[k] > r["max_area_km2"] * 1e6 and tot > 0:
                continue
            keep[k] = True
            tot += area[k]
        ok = keep
    rec = ok[lab] & cand
    if c["receiver"].get("mode", "generic") == "designated":
        rec = designated & domain & ~channel & ~river
    if lakes is not None:
        rec = rec | (lakes & ~channel)
    cls = np.full(major.shape, 4, np.int8)
    cls[major == 40] = 3
    cls[np.isin(major, [60, 70])] = 5
    cls[major == 50] = 2
    cls[major == 80] = 1
    cls[channel] = 1
    cls[rec] = 0
    cls[~domain] = -1
    info = {"mode": c["receiver"].get("mode", "generic"),
            "rule": __doc__.split("Classes")[0].strip(), "candidate_km2": float(cand.sum() * g.cell ** 2 / 1e6),
            "patches_kept": int(ok.sum()), "patches_candidate": int(n),
            "receiver_km2": float(rec.sum() * g.cell ** 2 / 1e6),
            "receiver_water_bodies_km2": float(((lakes & ~channel) if lakes is not None else rec & False).sum() * g.cell ** 2 / 1e6),
            "receiver_by_wc_km2": {int(k): float(((major == k) & rec).sum() * g.cell ** 2 / 1e6) for k in r["classes"]},
            "hand_receiver_p50_p90_m": [float(np.percentile(hand[rec], q)) for q in (50, 90)] if rec.any() else [],
            "capacity_m3": float(rec.sum() * g.cell ** 2 * r["deepen_m"]), "deepen_m": r["deepen_m"]}
    return rec, cls, info
