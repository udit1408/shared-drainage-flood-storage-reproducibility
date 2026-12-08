"""DEM and land cover on the city grid; surface-to-terrain correction; embankment visibility.

Generic rules:
- DEM: Copernicus GLO-30 (EGM2008 heights), bilinear onto the 30 m UTM grid.
- DSM -> DTM: GLO-30 is a surface model, so in built-up (WorldCover 50) and tree (10) cells the terrain is taken as the
  grey-scale morphological opening of the DEM over window_px x window_px cells (removes raised objects narrower than
  the window, keeps larger landforms), lowering capped at max_lowering_m. Water and OSM dyke/embankment cells are not
  changed. (Simple progressive-morphological-filter step; Zhang et al. 2003, IEEE TGRS 41:872.)
- WorldCover 10 m: nearest onto a 10 m grid aligned with the 30 m grid; per 30 m cell the count of each class (0-9)
  and the majority class.
"""

from __future__ import annotations

import numpy as np

from common import WC_NAMES, Grid, inputs

WC_CLASSES = sorted(WC_NAMES)


def _dem_path(c: dict, t: str) -> str:
    """Tile file for the DEM source in c["dem_source"] (default Copernicus GLO-30). DEM sensitivity (27 Oct):
    "fabdem" = FABDEM V1-2 (Hawker et al. 2022; bare earth, EGM2008), "nasadem" = NASADEM_HGT V001 (EGM96, read
    from the LP DAAC zip). Tiles are named from the Copernicus tile names (N21_00_E072_00 -> N21E072).
    "3dep" (29 Oct, Houston) = USGS 3DEP 1/3 arc-second lidar DTM, city window, converted NAVD88 -> EGM2008 with PROJ
    (inputs/<city>/3dep/*_egm08.tif; one file, any tile name maps to it).
    "ahn4" (6 Nov, Rotterdam) = AHN4 DTM 5 m tiles in m NAP (bare earth; no data on water and buildings), named by the
    tile stem in dem_tiles (inputs/<city>/ahn4_dtm5m/<stem>.tif), cell-averaged like 3DEP. Heights stay in NAP."""
    src = c.get("dem_source", "copernicus")
    if src == "3dep":
        return str(next(inputs(c, "3dep").glob("*_egm08.tif")))
    if src == "ahn4":
        return str(inputs(c, "ahn4_dtm5m") / f"{t}.tif")
    if src == "copernicus":
        return str(inputs(c, "dem") / f"{t}.tif")
    parts = t.split("_")
    tile = parts[4] + parts[6]                      # e.g. N21 + E072
    if src == "fabdem":
        return str(inputs(c, "fabdem") / f"{tile}_FABDEM_V1-2.tif")
    if src == "nasadem":
        lo = tile.lower()
        return f"/vsizip/{inputs(c, 'nasadem') / f'NASADEM_HGT_{lo}.zip'}/{lo}.hgt"
    raise SystemExit(f"unknown dem_source {src}")


def load_dem(c: dict, g: Grid) -> np.ndarray:
    import rasterio
    from rasterio.warp import Resampling, reproject

    out = np.full((g.ny, g.nx), np.nan, np.float32)
    for t in c["dem_tiles"]:
        with rasterio.open(_dem_path(c, t)) as src:
            tmp = np.full((g.ny, g.nx), np.nan, np.float32)
            # 3DEP is 10 m: cell average onto 30 m; the 30 m sources stay bilinear
            rs = Resampling.average if c.get("dem_source") in ("3dep", "ahn4") else Resampling.bilinear
            reproject(rasterio.band(src, 1), tmp, dst_transform=g.transform, dst_crs=f"EPSG:{g.crs}",
                      resampling=rs, dst_nodata=np.nan)
            out = np.where(np.isnan(out), tmp, out)
    return out


def load_dem_min(c: dict, g: Grid) -> np.ndarray:
    """Lowest source pixel in each grid cell (3DEP only): the lidar thalweg of channels narrower than a 30 m cell, which
    cell averaging fills in. Lidar returns the water surface at survey time, so this is an upper bound of the bed."""
    import rasterio
    from rasterio.warp import Resampling, reproject

    out = np.full((g.ny, g.nx), np.nan, np.float32)
    with rasterio.open(_dem_path(c, "")) as src:
        reproject(rasterio.band(src, 1), out, dst_transform=g.transform, dst_crs=f"EPSG:{g.crs}",
                  resampling=Resampling.min, dst_nodata=np.nan)
    return out


def load_worldcover(c: dict, g: Grid) -> tuple[np.ndarray, np.ndarray]:
    """(counts[k, ny, nx] of 10 m pixels of class WC_CLASSES[k] in each 30 m cell (0-9), majority class)."""
    import rasterio
    from rasterio.transform import from_origin
    from rasterio.warp import Resampling, reproject

    f = int(round(g.cell / 10.0))
    fine = np.zeros((g.ny * f, g.nx * f), np.uint8)
    tr = from_origin(g.x0, g.y1, g.cell / f, g.cell / f)
    for t in c["worldcover_tiles"]:
        p = next(inputs(c, c.get("worldcover_dir", "worldcover")).glob(f"*{t}_Map.tif"))
        with rasterio.open(p) as src:
            tmp = np.zeros_like(fine)
            reproject(rasterio.band(src, 1), tmp, dst_transform=tr, dst_crs=f"EPSG:{g.crs}",
                      resampling=Resampling.nearest, src_nodata=0, dst_nodata=0)
            fine = np.where(fine == 0, tmp, fine)
    blocks = fine.reshape(g.ny, f, g.nx, f)
    counts = np.stack([(blocks == k).sum(axis=(1, 3)) for k in WC_CLASSES]).astype(np.uint8)
    major = np.array(WC_CLASSES, np.uint8)[np.argmax(counts, axis=0)]
    major[counts.sum(0) == 0] = 0
    return counts, major


def wc_frac(counts: np.ndarray, cls: int) -> np.ndarray:
    return counts[WC_CLASSES.index(cls)].astype(np.float32) / max(float(counts.sum(0).max()), 1.0)


def dsm_to_dtm(z: np.ndarray, major: np.ndarray, protect: np.ndarray, cfg: dict) -> tuple[np.ndarray, dict]:
    from scipy import ndimage

    if not cfg.get("enable", True):
        return z.copy(), {"enabled": False}
    zf = np.where(np.isnan(z), np.nanmax(z), z)
    opened = ndimage.grey_opening(zf, size=(cfg["window_px"], cfg["window_px"]))
    target = np.isin(major, [10, 50]) & ~protect & np.isfinite(z)
    new = np.where(target, np.maximum(opened, z - cfg["max_lowering_m"]), z).astype(np.float32)
    d = (z - new)[target]
    return new, {"enabled": True, "window_px": cfg["window_px"], "max_lowering_m": cfg["max_lowering_m"],
                 "cells_changed": int(target.sum()), "lowering_mean_m": float(d.mean()) if d.size else 0.0,
                 "lowering_p50_p90_p99_m": [float(np.percentile(d, q)) for q in (50, 90, 99)] if d.size else [],
                 "rule": "WorldCover 10/50 cells: max(grey opening, z - cap); water and dyke cells unchanged"}


def embankment_report(z: np.ndarray, g: Grid, dykes: list, side_m=(150.0, 300.0)) -> dict:
    """Is each OSM dyke / embankment visible in the DEM? Crest = max DEM within one cell of the line, sampled every
    cell; land = median DEM in bands side_m away on both sides. Reports per named line and overall."""
    import shapely

    rows = []
    for d in dykes:
        ln = d["geom"]
        if ln.length < 300:
            continue
        s = np.arange(0, ln.length, g.cell)
        pts = shapely.line_interpolate_point(ln, s)
        xy = shapely.get_coordinates(pts)
        r, cc = g.rowcol(xy[:, 0], xy[:, 1])
        ok = (r >= 1) & (r < g.ny - 1) & (cc >= 1) & (cc < g.nx - 1)
        if ok.sum() < 5:
            continue
        r, cc = r[ok], cc[ok]
        crest = np.nanmax(np.stack([z[r + i, cc + j] for i in (-1, 0, 1) for j in (-1, 0, 1)]), axis=0)
        # side bands: offset curves
        land, sides = [], {}
        for off in (-side_m[1], -side_m[0], side_m[0], side_m[1]):
            try:
                oc = ln.offset_curve(off)
            except Exception:
                continue
            if oc.is_empty:
                continue
            q = shapely.get_coordinates(shapely.line_interpolate_point(oc, np.arange(0, oc.length, g.cell)))
            rr, ccc = g.rowcol(q[:, 0], q[:, 1])
            k = (rr >= 0) & (rr < g.ny) & (ccc >= 0) & (ccc < g.nx)
            land.append(z[rr[k], ccc[k]])
            sides.setdefault("left" if off < 0 else "right", []).append(z[rr[k], ccc[k]])
        side_med = {k: float(np.nanmedian(np.concatenate(v))) for k, v in sides.items()}
        landv = np.concatenate(land) if land else np.array([np.nan])
        rows.append({"osm_id": d["id"], "name": d["name"], "length_km": round(ln.length / 1e3, 2),
                     "crest_median_m": float(np.nanmedian(crest)), "crest_p10_m": float(np.nanpercentile(crest, 10)),
                     "land_median_m": float(np.nanmedian(landv)),
                     "crest_minus_land_m": float(np.nanmedian(crest) - np.nanmedian(landv)),
                     "land_side_median_m": side_med,
                     "crest_minus_lower_side_m": float(np.nanmedian(crest) - min(side_med.values())) if side_med else None})
    tot = sum(r["length_km"] for r in rows)
    vis = sum(r["length_km"] for r in rows if (r["crest_minus_lower_side_m"] or -9) >= 1.0)
    return {"lines": rows, "total_km": round(tot, 1), "visible_km_ge_1m": round(vis, 1),
            "rule": "crest = max DEM within 1 cell of the OSM line; land = median DEM 150-300 m either side; "
                    "visible if crest - median of the lower side >= 1 m"}
