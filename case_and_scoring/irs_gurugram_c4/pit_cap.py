"""Terrain pit cap for burn v2b (25 Oct 2026, PREREGISTRATION.md A4, third revision).

Step 1 (needs pyshp; floodastra-plus venv):
    python case/pit_cap.py exclusions    -> derived/terrain/pitcap_exclusions.geojson
Step 2 (needs scipy + scikit-image):
    python case/pit_cap.py detect        -> derived/terrain/pitcap_fill_1m.tif, pitcap_table.csv, pitcap_summary.json

Rule (fixed before any burn-v2b run): closed depressions of the v73 1 m DTM (morphological reconstruction by erosion,
nodata as outlet; a depression = connected pixels whose fill depth exceeds 0.05 m) are capped, i.e. filled to their
spill level, if
  - their maximum fill depth is > 2.0 m and their area is < 2,000 m2, and
  - they touch none of: the burn-v2 underpass and culvert pixels (burn_v2_delta_1m.tif != 0, 5 m buffer), the v73
    mapped water bodies, the MCG pond polygons (POND_POLY) and pond points (POND_POINT, 30 m buffer), the S3 receiver
    ponds of the production exchange table (point buffered to the storage area, as gurugram_case), the west wetlands.
Depressions larger than 2,000 m2 are left alone, including any deep pit nested inside them.
Tiles of 2,048 px with a 512 px margin; a depression is processed by the tile whose core holds its deepest pixel;
depressions touching the window edge are skipped (counted). Likely cause per capped pit is a label from its shape and
setting (building fraction and road presence of its pixels): "basement / excavation (inside building footprint)",
"excavation or quarry pit (open ground)", "road-side pit or drain sump (on road)"; it is a screening label only.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
T73 = REPO / "inputs/terrain_v73"
OUT = REPO / "derived/terrain"
EXCL = OUT / "pitcap_exclusions.geojson"
DEPTH_MIN, AREA_MAX, SINK_EPS = 2.0, 2000.0, 0.05
TILE, MARGIN = 2048, 512


def exclusions() -> None:
    import pandas as pd
    import shapefile
    import shapely
    import shapely.geometry

    geoms = []
    for f, buf in (("POND_POLY_MCG_LIMIT_AREA.shp", 0.0), ("POND_POINT_MCG_LIMIT_AREA.shp", 30.0)):
        for s in shapefile.Reader(str(REPO / "inputs/receivers" / f)).shapes():
            geoms.append((f.split("_MCG")[0], shapely.force_2d(shapely.geometry.shape(s.__geo_interface__)).buffer(buf or 0)))
    tab = pd.read_csv(REPO / "inputs/recharge/surface_recharge_exchange_table.csv")
    for r in tab[tab.structure_type == "pond"].itertuples():
        geoms.append(("receiver_pond", shapely.Point(r.x_m, r.y_m).buffer(float(np.sqrt(max(r.storage_area_m2, 1.0) / np.pi)))))
    wl = json.loads((REPO / "derived/wetlands/west_wetlands.geojson").read_text())
    for f in wl["features"]:
        geoms.append(("west_wetland", shapely.geometry.shape(f["geometry"])))
    fc = {"type": "FeatureCollection", "crs": "EPSG:32643",
          "features": [{"type": "Feature", "properties": {"kind": k}, "geometry": shapely.geometry.mapping(g)}
                       for k, g in geoms if not g.is_empty]}
    EXCL.write_text(json.dumps(fc))
    print(f"{len(fc['features'])} exclusion polygons -> {EXCL.relative_to(REPO)}")


def detect() -> None:
    import pandas as pd
    import rasterio
    import rasterio.features
    from pyproj import Transformer
    from rasterio.windows import Window
    from scipy import ndimage
    from skimage.morphology import reconstruction

    excl = [f["geometry"] for f in json.loads(EXCL.read_text())["features"]]
    Ti = Transformer.from_crs(32643, 4326, always_xy=True)
    rows, skipped_edge, cand, pits = [], 0, 0, []
    with rasterio.open(T73 / "dtm_1m.tif") as src, \
            rasterio.open(OUT / "burn_v2_delta_1m.tif") as dsrc, \
            rasterio.open(T73 / "mapped_water_unverified_1m.tif") as wsrc, \
            rasterio.open(T73 / "building_obstacles_1m.tif") as bsrc, \
            rasterio.open(T73 / "road_presence_1m.tif") as rsrc:
        H, W = src.height, src.width
        prof = src.profile.copy()
        prof.update(compress="deflate", predictor=3, tiled=True, blockxsize=512, blockysize=512, nodata=0.0, dtype="float32")
        if True:
            for r0 in range(0, H, TILE):
                for c0 in range(0, W, TILE):
                    core = Window(c0, r0, min(TILE, W - c0), min(TILE, H - r0))
                    big = Window(max(c0 - MARGIN, 0), max(r0 - MARGIN, 0), 0, 0)
                    big = Window(big.col_off, big.row_off, min(c0 + TILE + MARGIN, W) - big.col_off,
                                 min(r0 + TILE + MARGIN, H) - big.row_off)
                    z = src.read(1, window=big, masked=True)
                    valid = ~np.ma.getmaskarray(z)
                    if valid.sum() < 100:
                        continue
                    zz = np.where(valid, z.data, -1e4).astype(np.float64)
                    seed = np.full(zz.shape, zz[valid].max() + 1.0)
                    seed[0, :], seed[-1, :], seed[:, 0], seed[:, -1] = zz[0, :], zz[-1, :], zz[:, 0], zz[:, -1]
                    seed = np.maximum(seed, zz)
                    filled = reconstruction(seed, zz, method="erosion")
                    dep = np.where(valid, filled - zz, 0.0)
                    lab, n = ndimage.label(dep > SINK_EPS)
                    if n == 0:
                        continue
                    idx = np.arange(1, n + 1)
                    area = ndimage.sum(np.ones_like(dep), lab, idx)
                    dmax = ndimage.maximum(dep, lab, idx)
                    sel = idx[(dmax > DEPTH_MIN) & (area < AREA_MAX)]
                    if sel.size == 0:
                        continue
                    t = src.window_transform(big)
                    ex = rasterio.features.geometry_mask(excl, zz.shape, t, invert=True) if excl else np.zeros(zz.shape, bool)
                    wat = wsrc.read(1, window=big, boundless=True, fill_value=0)[: zz.shape[0], : zz.shape[1]] > 0
                    dl = dsrc.read(1, window=big, boundless=True, fill_value=0)[: zz.shape[0], : zz.shape[1]] != 0
                    dl = ndimage.binary_dilation(dl, iterations=5)
                    bad = ex | wat | dl
                    bld = bsrc.read(1, window=big, boundless=True, fill_value=0)[: zz.shape[0], : zz.shape[1]] > 0
                    rd = rsrc.read(1, window=big, boundless=True, fill_value=0)[: zz.shape[0], : zz.shape[1]] == 1
                    objs = ndimage.find_objects(lab)
                    cr0, cc0 = r0 - big.row_off, c0 - big.col_off
                    for k in sel:
                        sl = objs[k - 1]
                        m = lab[sl] == k
                        cand += 1
                        if sl[0].start == 0 or sl[1].start == 0 or sl[0].stop == zz.shape[0] or sl[1].stop == zz.shape[1]:
                            skipped_edge += 1
                            continue
                        dk = np.where(m, dep[sl], -1)
                        ir, ic = np.unravel_index(np.argmax(dk), dk.shape)
                        gr, gc_ = ir + sl[0].start, ic + sl[1].start
                        if not (cr0 <= gr < cr0 + core.height and cc0 <= gc_ < cc0 + core.width):
                            continue                     # owned by another tile
                        if bad[sl][m].any():
                            continue
                        lvl = float(filled[sl][m].max())
                        bf, rf = float(bld[sl][m].mean()), float(rd[sl][m].mean())
                        cause = ("basement / excavation (inside building footprint)" if bf >= 0.5 else
                                 "road-side pit or drain sump (on road)" if rf >= 0.5 else "excavation or quarry pit (open ground)")
                        x, y = t * (gc_ + 0.5, gr + 0.5)
                        lon, lat = Ti.transform(x, y)
                        rows.append({"lat": round(lat, 6), "lon": round(lon, 6), "x": round(x, 1), "y": round(y, 1),
                                     "max_depth_m": round(float(dep[gr, gc_]), 2), "area_m2": int(m.sum()),
                                     "volume_m3": round(float(dep[sl][m].sum()), 1), "spill_level_m": round(lvl, 2),
                                     "building_fraction": round(bf, 2), "road_fraction": round(rf, 2), "likely_cause": cause})
                        rr, cc = np.nonzero(m)
                        pits.append((rr + sl[0].start + big.row_off, cc + sl[1].start + big.col_off, lvl))
        with rasterio.open(OUT / "pitcap_fill_1m.tif", "w", **prof) as dst:     # fill level on capped pixels, 0 elsewhere
            for r0 in range(0, H, TILE):
                dst.write(np.zeros((min(TILE, H - r0), W), np.float32), 1, window=Window(0, r0, W, min(TILE, H - r0)))
        with rasterio.open(OUT / "pitcap_fill_1m.tif", "r+") as dst:
            for rr, cc, lvl in pits:
                w = Window(int(cc.min()), int(rr.min()), int(cc.max() - cc.min() + 1), int(rr.max() - rr.min() + 1))
                a = dst.read(1, window=w)
                a[rr - rr.min(), cc - cc.min()] = lvl
                dst.write(a, 1, window=w)
    tab = pd.DataFrame(rows)
    tab.to_csv(OUT / "pitcap_table.csv", index=False)
    summ = {"rule": __doc__, "candidates_deep_small": cand, "skipped_touching_window_edge": skipped_edge,
            "capped": len(rows), "capped_area_m2": int(tab.area_m2.sum()) if len(tab) else 0,
            "capped_volume_m3": float(tab.volume_m3.sum()) if len(tab) else 0.0,
            "by_cause": tab.likely_cause.value_counts().to_dict() if len(tab) else {}}
    (OUT / "pitcap_summary.json").write_text(json.dumps(summ, indent=1))
    print(json.dumps({k: v for k, v in summ.items() if k != "rule"}, indent=1))


if __name__ == "__main__":
    {"exclusions": exclusions, "detect": detect}[sys.argv[1]]()
