"""Design rain: GEV on annual 1-day maxima, 100-yr 1-day depth, 12 h design hyetograph, storm sizes.

Generic rules:
- Daily series: IMERG Final daily V07 (0.1 deg) or IMD 0.25 deg; the city series is the mean over the grid cells whose
  centres lie inside rain_box_ll (areal mean, as the Surat 2 x 2 IMD cells).
- Annual maxima of the city series (calendar years); GEV fitted by maximum likelihood (scipy.stats.genextreme);
  return levels T = 2 ... 500 yr; the return period of any depth from the fitted GEV.
- Design hyetograph: the 100-yr 1-day depth falls in storm_hours (12 h) as a symmetric triangle in 15 min blocks
  (peak intensity = 2 x mean at mid-storm). Storm sizes multiply the whole hyetograph.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

from common import derived, inputs

T_LIST = [2, 5, 10, 25, 50, 100, 200, 500]


def imd_series(c: dict):
    """IMD 0.25 deg daily gridded rainfall (netCDF3, one file per year), mean of the cells inside rain_box_ll."""
    from scipy.io import netcdf_file

    cache = derived(c) / "rain_imd_series.npz"
    if cache.exists():
        z = np.load(cache)
        return z["dates"], z["s"], z["v"], list(z["cells"])
    src = Path(c.get("imd_dir", str(Path.home() / "final_100_dam_hydrology/_sources/regional/imd_daily_grid")))
    lo0, la0, lo1, la1 = c["rain_box_ll"]
    dates, vals, cells = [], [], None
    for y in range(c["imd_years"][0], c["imd_years"][1] + 1):
        f = src / f"ind{y}_rfp25.nc"
        if not f.exists():
            continue
        nc = netcdf_file(str(f), "r", mmap=False)
        lon, lat = nc.variables["LONGITUDE"][:].copy(), nc.variables["LATITUDE"][:].copy()
        ii = np.flatnonzero((lon >= lo0) & (lon <= lo1))
        jj = np.flatnonzero((lat >= la0) & (lat <= la1))
        r = nc.variables["RAINFALL"][:, jj[0]:jj[-1] + 1, ii[0]:ii[-1] + 1].astype(float).copy()
        nc.close()
        r[r < 0] = np.nan
        r = r.reshape(r.shape[0], -1)
        cells = [f"{lon[i]:.2f}_{lat[j]:.2f}" for j in jj for i in ii]
        d0 = np.datetime64(f"{y}-01-01")
        dates += [str(d0 + k).replace("-", "") for k in range(r.shape[0])]
        vals.append(r)
    v = np.vstack(vals)
    s = np.nanmean(v, axis=1)
    np.savez_compressed(cache, dates=np.array(dates), s=s, v=v, cells=np.array(cells))
    return np.array(dates), s, v, cells


def city_series(c: dict):
    if c.get("rain_source") == "imd":
        return imd_series(c)
    p = next(inputs(c, "imerg").glob("imerg_v07_daily_*.csv"))
    rows = list(csv.reader(open(p)))
    head, data = rows[0], rows[1:]
    lo0, la0, lo1, la1 = c["rain_box_ll"]
    cols = [k for k, h in enumerate(head[1:], 1)
            if lo0 <= float(h.split("_")[0]) <= lo1 and la0 <= float(h.split("_")[1]) <= la1]
    dates = np.array([r[0] for r in data])
    v = np.array([[float(r[k]) for k in cols] for r in data])
    v[v < 0] = np.nan
    return dates, np.nanmean(v, axis=1), v, [head[k] for k in cols]


def gev_fit(amax: np.ndarray):
    from scipy.stats import genextreme

    shape, loc, scale = genextreme.fit(amax)
    rl = {T: float(genextreme.isf(1.0 / T, shape, loc, scale)) for T in T_LIST}

    def rp(depth):
        p = genextreme.sf(depth, shape, loc, scale)
        return float(1.0 / p) if p > 0 else float("inf")
    return {"shape_scipy_c": float(shape), "loc": float(loc), "scale": float(scale), "return_levels_mm": rl}, rp


def bootstrap_rl(amax, T=100, n=500, seed=0):
    from scipy.stats import genextreme

    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        s = rng.choice(amax, amax.size, replace=True)
        try:
            c_, l_, sc_ = genextreme.fit(s)
            out.append(genextreme.isf(1.0 / T, c_, l_, sc_))
        except Exception:
            pass
    out = np.array(out)
    out = out[np.isfinite(out) & (out < 10 * amax.max())]
    return [float(np.percentile(out, 5)), float(np.percentile(out, 95))]


def hyetograph(depth_mm: float, hours: float, block_min: float = 15.0):
    """Symmetric triangular hyetograph: (block start s, block end s, intensity mm/h)."""
    nb = int(round(hours * 60 / block_min))
    mid = (np.arange(nb) + 0.5) / nb
    w = 1.0 - np.abs(2 * mid - 1)
    w = w / w.sum()
    depth = depth_mm * w
    t0 = np.arange(nb) * block_min * 60.0
    return t0, t0 + block_min * 60.0, depth / (block_min / 60.0)


def design(c: dict) -> dict:
    dates, s, v, cells = city_series(c)
    years = np.array([int(d[:4]) for d in dates])
    yrs = [y for y in np.unique(years) if (years == y).sum() >= 330]
    amax = np.array([np.nanmax(s[years == y]) for y in yrs])
    amax_dates = [str(dates[years == y][np.nanargmax(s[years == y])]) for y in yrs]
    fit, rp = gev_fit(amax)
    d100 = fit["return_levels_mm"][100]
    out = {"source": c["rain_source"], "cells": cells, "n_cells": len(cells), "years": [int(yrs[0]), int(yrs[-1])],
           "n_years": len(yrs), "annual_max_mm": [round(float(a), 1) for a in amax], "annual_max_dates": amax_dates,
           "rx1day_mean_mm": float(amax.mean()), "rx1day_max_mm": float(amax.max()),
           "cell_max_daily_mm": float(np.nanmax(v)), "gev": fit, "rl100_ci90_mm": bootstrap_rl(amax),
           "design_depth_mm": d100, "storm_hours": c["storm_hours"],
           "hyetograph": "symmetric triangle, 15 min blocks, peak at mid-storm (2 x mean intensity)",
           "storm_sizes": {f"x{k:.1f}": {"depth_mm": k * d100, "return_period_yr": rp(k * d100)} for k in c["storm_scales"]}}
    (derived(c) / "rain_design.json").write_text(json.dumps(out, indent=1))
    return out


if __name__ == "__main__":
    import sys

    from common import load_city
    print(json.dumps(design(load_city(sys.argv[1])), indent=1))
