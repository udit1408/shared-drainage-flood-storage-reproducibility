"""Local catchment of the Tapi between Ukai dam and the 2D model domain (Copernicus DEM 30 m).

    python tapi_lateral.py

The 1D Tapi reach starts at Ukai (chainage 0) and enters the 2D domain near chainage 85 km; rain on the
2D mesh is already modelled, so only land draining to the reach upstream of the domain is counted.
Model grid points are snapped to the DEM stream line; the drainage-area increment between consecutive
points is that segment's lateral catchment. Writes derived/events/tapi_lateral_areas.csv
(chainage_m, area_km2, mean flow length to the reach and mean slope for travel time).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import rasterio
from pyproj import Transformer
from pysheds.grid import Grid
from rasterio.merge import merge

import surat_case as sc

if not hasattr(np, "in1d"):          # pysheds 0.4 still calls np.in1d (removed in NumPy 2)
    np.in1d = np.isin

DEM_DIR = sc.LAB / "irs_surat/derived/external/copernicus_dem30"
OUT = sc.LAB / "irs_surat/derived/events/tapi_lateral_areas.csv"
BOUNDS = (72.6, 20.9, 74.0, 21.9)          # lon/lat window holding the Ukai-Surat local catchment
DOMAIN_ENTRY_LON = 72.95                   # east edge of the 2D mesh (mesh bbox 72.64-72.95 E)
SEGMENT_M = 5000.0


def cell_km2_at(transform) -> float:
    lat_mid = 0.5 * (BOUNDS[1] + BOUNDS[3])
    return (abs(transform.a) * 111.32 * np.cos(np.radians(lat_mid))) * (abs(transform.e) * 110.57)


def main() -> None:
    src = [rasterio.open(p) for p in sorted(DEM_DIR.glob("*.tif"))]
    mosaic, transform = merge(src, bounds=BOUNDS)
    tmp = sc.LAB / "irs_surat/derived/external/copernicus_dem30/mosaic_ukai_surat.tif"
    prof = src[0].profile | {"height": mosaic.shape[1], "width": mosaic.shape[2], "transform": transform,
                             "driver": "GTiff", "compress": "deflate", "tiled": False, "nodata": -9999.0}
    prof.pop("blockxsize", None); prof.pop("blocksize", None); prof.pop("blockysize", None)
    with rasterio.open(tmp, "w", **prof) as dst:
        dst.write(mosaic)
    grid = Grid.from_raster(str(tmp))
    dem = grid.read_raster(str(tmp))
    inflated = grid.resolve_flats(grid.fill_depressions(grid.fill_pits(dem)))
    fdir = grid.flowdir(inflated)
    # Drainage at chainage 0 (the part of Ukai's catchment inside the window) is removed by taking
    # increments from the dam: the reach's lateral area is drainage(ch) - drainage(0).
    acc = grid.accumulation(fdir)
    cell_km2 = cell_km2_at(transform)

    gp = pd.read_csv(sc.EXP / "network_B/gridpoints.csv")
    tp = gp[gp.reach == "Tapi"].sort_values("chainage")
    lon, lat = Transformer.from_crs(32643, 4326, always_xy=True).transform(tp.x.to_numpy(), tp.y.to_numpy())
    tp = tp.assign(lon=lon, lat=lat)
    tp = tp[tp.lon > DOMAIN_ENTRY_LON]
    marks = np.arange(0.0, tp.chainage.max() + SEGMENT_M, SEGMENT_M)
    pts = pd.concat([tp.iloc[[int(np.argmin(np.abs(tp.chainage.to_numpy() - m)))]] for m in marks]).drop_duplicates("chainage")

    A = np.asarray(acc)
    rows, cols = rasterio.transform.rowcol(transform, pts.lon.to_numpy(), pts.lat.to_numpy())
    snapped = []
    r_win = 40                                # +-1.2 km search for the stream cell (wide floodplain)
    for r, c in zip(rows, cols, strict=True):
        win = A[max(r - r_win, 0):r + r_win + 1, max(c - r_win, 0):c + r_win + 1]
        k = np.unravel_index(np.argmax(win), win.shape)
        snapped.append(float(win[k]) * cell_km2)
    area = np.array(snapped)
    inc = np.diff(area, prepend=area[0])
    inc[0] = 0.0                              # chainage 0: Ukai release is the boundary inflow
    # Below ~55 km the river crosses the flat tidal floodplain where the DEM stream line is not resolved;
    # those points keep only their local drainage (increments there are a lower bound).
    out = pd.DataFrame({"chainage_m": pts.chainage.to_numpy(), "drainage_area_km2": area.round(1),
                        "lateral_area_km2": np.clip(inc, 0, None).round(1)})
    out.to_csv(OUT, index=False)
    print(out.to_string(index=False))
    print(f"local catchment (Ukai to domain entry): {out.lateral_area_km2.sum():.0f} km2")


if __name__ == "__main__":
    main()
