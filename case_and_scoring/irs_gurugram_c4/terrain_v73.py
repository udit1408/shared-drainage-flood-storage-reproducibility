"""Per-triangle statistics of the v73 1 m terrain package on the production mesh.

    python case/terrain_v73.py      # -> derived/terrain_v73_cells.npz (original triangle order)
    python case/terrain_v73.py --dtm derived/terrain/dtm_1m_burn_v1.tif --delta derived/terrain/burn_v1_delta_1m.tif \
        [--road-lower 0.3] --out derived/terrain/cells_burn_v1.npz     # burned DTM (case/terrain_burn.py)

Each 1 m pixel is assigned to the triangle containing its centre (GDAL rasterize, all_touched=False);
triangles smaller than one pixel centre get none (n_pix = 0) and keep the production bed. Per triangle:
pixel count, count inside the municipal mask, mean and minimum DTM, and the fractions of building
obstacle, road presence and mapped (unverified) water pixels. The script reads strips of 1024 rows,
so peak memory is the label raster (2.6 GB) plus one strip.
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import rasterio
import rasterio.features
import shapely
from rasterio.windows import Window

REPO = Path(__file__).resolve().parents[1]
T73 = REPO / "inputs/terrain_v73"
OUT = REPO / "derived/terrain_v73_cells.npz"
STRIP = 1024


def main(dtm_path: Path | None = None, out: Path | None = None, road_lower: float = 0.0,
         delta_path: Path | None = None) -> None:
    """Per-triangle statistics. With road_lower > 0, road-presence pixels not touched by the burn (delta == 0) are
    lowered by road_lower before the statistics (road-below-plot sensitivity on the 1 m raster)."""
    dtm_path = dtm_path or T73 / "dtm_1m.tif"
    out = out or OUT
    t0 = time.time()
    m = np.load(REPO / "inputs/mesh/citywide_anuga_mesh_arrays.npz")
    xy, tri = m["nodes_world"], m["triangles"].astype(np.int64)
    n = tri.shape[0]
    polys = shapely.polygons(xy[tri])
    with rasterio.open(dtm_path) as src:
        H, W, transform, nodata = src.height, src.width, src.transform, src.nodata
    label = rasterio.features.rasterize(zip(polys, np.arange(n, dtype=np.int32)), out_shape=(H, W),
                                        transform=transform, fill=-1, dtype="int32", all_touched=False)
    print(f"rasterized {n} triangles in {time.time()-t0:.0f} s", flush=True)
    cnt = np.zeros(n, np.int64)
    muni = np.zeros(n, np.int64)
    s_z = np.zeros(n)
    z_min = np.full(n, np.inf)
    s_b = np.zeros(n)
    s_r = np.zeros(n)
    s_w = np.zeros(n)
    files = {k: rasterio.open(T73 / f) for k, f in ( ("m", "municipal_city_mask_1m.tif"),
                                                     ("b", "building_obstacles_1m.tif"), ("r", "road_presence_1m.tif"),
                                                     ("w", "mapped_water_unverified_1m.tif"))}
    files["z"] = rasterio.open(dtm_path)
    dsrc = rasterio.open(delta_path) if delta_path else None
    for r0 in range(0, H, STRIP):
        win = Window(0, r0, W, min(STRIP, H - r0))
        lab = label[r0:r0 + win.height].ravel()
        ok = lab >= 0
        z = files["z"].read(1, window=win).ravel()
        ok &= np.isfinite(z) & (z != nodata)
        if road_lower:
            untouched = (dsrc.read(1, window=win).ravel() == 0) if dsrc is not None else True
            rd = files["r"].read(1, window=win).ravel() == 1
            z = np.where(rd & untouched & ok, z - road_lower, z)
        L = lab[ok]
        zz = z[ok].astype(np.float64)
        cnt += np.bincount(L, minlength=n)
        s_z += np.bincount(L, weights=zz, minlength=n)
        np.minimum.at(z_min, L, zz)
        for key, acc in (("m", None), ("b", s_b), ("r", s_r), ("w", s_w)):
            v = files[key].read(1, window=win).ravel()[ok]
            v = (v == 1).astype(np.float64)
            if key == "m":
                muni += np.bincount(L, weights=v, minlength=n).astype(np.int64)
            else:
                acc += np.bincount(L, weights=v, minlength=n)
        print(f"rows {r0}-{r0+win.height}  {time.time()-t0:.0f} s", flush=True)
    for f in files.values():
        f.close()
    safe = np.maximum(cnt, 1)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, n_pix=cnt, n_municipal=muni, dtm_mean_m=np.where(cnt > 0, s_z / safe, np.nan),
                        dtm_min_m=np.where(cnt > 0, z_min, np.nan), building_frac=s_b / safe,
                        road_frac=s_r / safe, water_frac=s_w / safe)
    print(f"wrote {out} in {time.time()-t0:.0f} s; triangles without pixels: {(cnt == 0).sum()}")


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--dtm", default=None)
    ap.add_argument("--delta", default=None)
    ap.add_argument("--road-lower", type=float, default=0.0)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    main(Path(a.dtm) if a.dtm else None, Path(a.out) if a.out else None, a.road_lower, Path(a.delta) if a.delta else None)


def edge_open_fraction_v73(nodes_xy: np.ndarray, edge_nodes: np.ndarray, spacing_m: float = 1.0) -> np.ndarray:
    """Open fraction per edge = share of points along the edge (1 m spacing, >= 3 points, ends excluded)
    that do not fall on a v73 building-obstacle pixel. Points outside the raster count as open."""
    with rasterio.open(T73 / "building_obstacles_1m.tif") as src:
        bld = src.read(1) == 1
        inv = ~src.transform
    p0, p1 = nodes_xy[edge_nodes[:, 0]], nodes_xy[edge_nodes[:, 1]]
    length = np.hypot(*(p1 - p0).T)
    k = np.maximum(3, np.ceil(length / spacing_m)).astype(np.int64)
    edge = np.repeat(np.arange(len(k)), k)
    start = np.cumsum(k) - k
    j = np.arange(edge.size) - np.repeat(start, k)
    s = (j + 0.5) / np.repeat(k, k)
    pts = p0[edge] + s[:, None] * (p1 - p0)[edge]
    col, row = inv * (pts[:, 0], pts[:, 1])
    col, row = np.floor(col).astype(np.int64), np.floor(row).astype(np.int64)
    ok = (row >= 0) & (row < bld.shape[0]) & (col >= 0) & (col < bld.shape[1])
    blocked = np.zeros(edge.size, bool)
    blocked[ok] = bld[row[ok], col[ok]]
    return (1.0 - np.bincount(edge, weights=blocked, minlength=len(k)) / k).astype(np.float32)


def crossing_cells(centroids_xy: np.ndarray, triangles_xy: np.ndarray) -> np.ndarray:
    """Original triangle index containing each v73 road-drain crossing point (-1 if none)."""
    import json

    d = json.loads((T73 / "road_drain_crossings.geojson").read_text())
    pts = shapely.points([f["geometry"]["coordinates"][:2] for f in d["features"]])
    tree = shapely.STRtree(shapely.polygons(triangles_xy))
    hit = tree.query(pts, predicate="within")
    out = np.full(len(pts), -1, np.int64)
    out[hit[0]] = hit[1]
    return out
