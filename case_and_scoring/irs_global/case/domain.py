"""Model domain on the grid.

Generic rule:
1. Urban core: cells whose built-up share (WorldCover 50) averaged over a window_m square is >= builtup_frac; the
   connected part containing the city-centre seed (plus the parts containing any extra_seeds_ll: cities split by
   their boundary river, e.g. Ahmedabad east and west of the Sabarmati).
2. Urban extent: the core grown by buffer_m.
3. Contributing land: cells whose flow path (priority-flood pointers on the DTM, boundary rivers as outlets) passes
   through the urban extent, limited to catchment_max_km from it.
4. Boundary strip (the coastal strip of the plan, and its river analogue): land within strip_km of the urban extent
   that drains directly to the boundary water (river or sea) - the floodplain between the city and its river/sea.
5. Domain = (2) U (3) U (4), minus boundary-water cells; the connected part containing the seed; holes filled.
6. Cell budget: if 2 x pixels > max_cells (two triangles per pixel), catchment_max_km is halved until it fits, then
   the buffer.
"""

from __future__ import annotations

import numpy as np

from common import Grid, to_utm
from hydro import outlet_of, through
from terrain import wc_frac


def urban_density(wc_counts, g: Grid, window_m: float) -> np.ndarray:
    from scipy import ndimage

    k = max(int(round(window_m / g.cell)) | 1, 1)
    return ndimage.uniform_filter(wc_frac(wc_counts, 50), size=k, mode="constant")


def outlet_domain(c: dict, g: Grid, river, down, order, valid, acc, include=None):
    """City option domain_outlets (built-up wall to wall, e.g. Bangalore): domain = catchments of named valley outlets
    (priority-flood pointers; each outlet snapped to the highest-accumulation cell within outlet_snap_m, default 1 km), added in config order
    while the cell budget allows; designated receivers inside are kept; holes filled."""
    from scipy import ndimage
    from common import to_utm

    t = to_utm(c)
    X = g.x0 + (np.arange(g.nx) + 0.5) * g.cell
    Y = g.y1 - (np.arange(g.ny) + 0.5) * g.cell
    dom = np.zeros((g.ny, g.nx), bool)
    used, rows = [], []
    for o in c["domain_outlets"]:
        x, y = t.transform(*o["ll"])
        rs = c.get("outlet_snap_m", 1000.0)
        ci = np.flatnonzero(np.abs(X - x) <= rs)
        ri = np.flatnonzero(np.abs(Y - y) <= rs)
        sub = acc[ri.min():ri.max() + 1, ci.min():ci.max() + 1]
        r0, c0 = np.unravel_index(np.argmax(sub), sub.shape)
        seed = np.zeros_like(dom)
        seed[ri.min() + r0, ci.min() + c0] = True
        catch = through(down, order, seed) & valid & ~river
        new = dom | catch
        new = ndimage.binary_fill_holes(new) & valid & ~river
        rows.append({"name": o["name"], "catchment_km2": float(catch.sum() * g.cell ** 2 / 1e6),
                     "outlet_acc_km2": float(sub.max())})
        if 2 * new.sum() > c["max_cells"] and dom.any():
            rows[-1]["added"] = False
            continue
        rows[-1]["added"] = True
        dom = new
        used.append(o["name"])
    n = int(dom.sum())
    info = {"mode": "outlet catchments", "outlets": rows, "domain_km2": float(n * g.cell ** 2 / 1e6), "pixels": n,
            "triangles": 2 * n, "fits_budget": 2 * n <= c["max_cells"]}
    return dom, info


def build(c: dict, g: Grid, wc_counts, river: np.ndarray, down, order, valid: np.ndarray, include=None):
    from scipy import ndimage

    u = c["urban"]
    seeds = [g.rowcol(*_seed_xy(c))] + [g.rowcol(*to_utm(c).transform(*ll)) for ll in c.get("extra_seeds_ll", [])]
    dens = urban_density(wc_counts, g, u["window_m"])
    core = (dens >= u["builtup_frac"]) & valid & ~river
    lab, _ = ndimage.label(core)
    sids = {int(lab[s]) for s in seeds}
    if 0 in sids:
        raise SystemExit("a city seed is not in the urban core: check centre_ll / extra_seeds_ll / builtup_frac")
    core = np.isin(lab, list(sids))
    dist_core = ndimage.distance_transform_edt(~core) * g.cell
    cmax, buf = c["catchment_max_km"] * 1e3, u["buffer_m"]
    strip_m = c.get("strip_km", 3.0) * 1e3
    to_bwater = river.ravel()[outlet_of(down, order)].reshape(river.shape)
    info = {}
    for _ in range(12):
        ext = (dist_core <= buf) & valid & ~river
        thr = through(down, order, ext)
        dist_ext = ndimage.distance_transform_edt(~ext) * g.cell
        strip = to_bwater & (dist_ext <= strip_m)
        dom = (ext | (thr & (dist_ext <= cmax)) | strip) & valid & ~river
        if include is not None:                 # designated receivers are part of the system by design
            dom |= include & valid & ~river
        lab, _ = ndimage.label(dom)
        keep = {lab[s] for s in seeds} | (set(np.unique(lab[include & dom]).tolist()) - {0} if include is not None else set())
        dom = np.isin(lab, list(keep))
        dom = ndimage.binary_fill_holes(dom) & ~river & valid
        lab, _ = ndimage.label(dom)
        keep = {lab[s] for s in seeds} | (set(np.unique(lab[include & dom]).tolist()) - {0} if include is not None else set())
        dom = np.isin(lab, list(keep))
        n = int(dom.sum())
        info = {"urban_core_km2": float(core.sum() * g.cell ** 2 / 1e6),
                "urban_extent_km2": float(ext.sum() * g.cell ** 2 / 1e6),
                "contributing_outside_extent_km2": float((dom & ~ext & ~strip).sum() * g.cell ** 2 / 1e6),
                "strip_outside_extent_km2": float((dom & ~ext & strip).sum() * g.cell ** 2 / 1e6), "strip_km": strip_m / 1e3,
                "domain_km2": float(n * g.cell ** 2 / 1e6), "pixels": n, "triangles": 2 * n,
                "catchment_max_km": cmax / 1e3, "buffer_m": buf,
                "builtup_frac": u["builtup_frac"], "window_m": u["window_m"]}
        if 2 * n <= c["max_cells"]:
            break
        if strip_m > 1000:
            strip_m /= 2
        elif cmax > 1000:
            cmax /= 2
        else:
            buf /= 2
    info["fits_budget"] = 2 * info["pixels"] <= c["max_cells"]
    return dom, core, ext, dens, info


def _seed_xy(c):
    from common import to_utm
    return to_utm(c).transform(*c["centre_ll"])
