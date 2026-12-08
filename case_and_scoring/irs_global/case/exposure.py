"""People and buildings per grid cell (as the Surat exposure: GHS-POP density at the cell centre x cell area;
Microsoft building footprint centroids counted per cell)."""

from __future__ import annotations

import gzip
import json

import numpy as np

from common import Grid, inputs, to_utm


def people(c: dict, g: Grid) -> np.ndarray:
    import rasterio
    from pyproj import Transformer

    import zipfile
    z = next(inputs(c, "ghspop").glob("*.zip"))
    tif = next(n for n in zipfile.ZipFile(z).namelist() if n.endswith(".tif"))
    with rasterio.open(f"zip://{z}!/{tif}") as src:
        X, Y = g.centres()
        x, y = Transformer.from_crs(g.crs, src.crs, always_xy=True).transform(X.ravel(), Y.ravel())
        rows, cols = rasterio.transform.rowcol(src.transform, x, y)
        rows, cols = np.asarray(rows), np.asarray(cols)
        band = src.read(1).astype(np.float64)
        cell_m2 = abs(src.transform.a * src.transform.e)
    ok = (rows >= 0) & (rows < band.shape[0]) & (cols >= 0) & (cols < band.shape[1])
    dens = np.zeros(X.size)
    dens[ok] = np.clip(band[rows[ok], cols[ok]], 0, None) / cell_m2
    return (dens * g.cell ** 2).reshape(g.ny, g.nx)


def buildings(c: dict, g: Grid) -> tuple[np.ndarray, np.ndarray]:
    t = to_utm(c)
    count = np.zeros((g.ny, g.nx))
    area = np.zeros((g.ny, g.nx))
    for f in sorted(inputs(c, "msbuildings").glob("*.csv.gz")):
        cx, cy, fa = [], [], []
        with gzip.open(f, "rt") as fh:
            for line in fh:
                ring = np.asarray(json.loads(line)["geometry"]["coordinates"][0])
                x, y = t.transform(ring[:, 0], ring[:, 1])
                cx.append(np.mean(x[:-1]) if len(x) > 1 else x[0])
                cy.append(np.mean(y[:-1]) if len(y) > 1 else y[0])
                fa.append(0.5 * abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1))))
        r, cc = g.rowcol(np.array(cx), np.array(cy))
        ok = (r >= 0) & (r < g.ny) & (cc >= 0) & (cc < g.nx)
        np.add.at(count, (r[ok], cc[ok]), 1.0)
        np.add.at(area, (r[ok], cc[ok]), np.asarray(fa)[ok])
    return count, area
