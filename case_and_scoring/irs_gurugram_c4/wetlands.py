"""Delineation of the west-side designated wetlands (Basai, Najafgarh jheel Gurugram side) from mesh data.

No external wetland polygons are used (none are in the production inputs; OSM would need a download).
Method, on the production mesh (original triangle indices):

1. Water seeds: connected components (edge adjacency) of cells with lulc_class 1 (water) or 4 (flooded
   vegetation), or >= 50 % v73 mapped-water pixels, and building_fraction < 0.5. A component is a seed of a wetland if any of its cells lies
   within SEED_RADIUS_M of one of the wetland's reference centres and its area is >= MIN_SEED_AREA_M2.
2. Low-ground fringe: from the seeds, grow through edge-connected "open" cells (lulc != 7 built,
   building_fraction < 0.25, not road) whose terrain is <= Z_REF + DZ_M, within SEED_RADIUS_M + 500 m.
   Z_REF = median terrain of the seed cells.
3. Basai has no water cell at its reference point (lulc = crops there): a second seed is the lowest open
   cell within 300 m of the centre, grown the same way with Z_REF = its own terrain.

DZ_M is the main uncertainty; ``sensitivity()`` reports areas for DZ_M in {0, 0.5, 1.0} m and for the
seed radius. Cells outside the production valid domain (MCG limit) are flagged; the case activates them.
"""

from __future__ import annotations

import numpy as np

CENTRES = {
    "Basai": [(694434.0, 3150986.0)],
    "Najafgarh": [(690800.0, 3157470.0), (688880.0, 3155220.0)],
}
WETLAND_ID = {"Basai": 1, "Najafgarh": 2}
SEED_RADIUS_M = {"Basai": 1500.0, "Najafgarh": 3000.0}
MIN_SEED_AREA_M2 = 5000.0
DZ_M = {"Basai": 0.5, "Najafgarh": 0.0}


def cell_adjacency(triangles: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Pairs (a, b) of edge-sharing triangles."""
    t = np.asarray(triangles, dtype=np.int64)
    e = np.sort(np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]), axis=1)
    cell = np.tile(np.arange(t.shape[0]), 3)
    key = e[:, 0] * (int(t.max()) + 1) + e[:, 1]
    o = np.argsort(key, kind="stable")
    k = key[o]
    same = k[1:] == k[:-1]
    return cell[o][:-1][same], cell[o][1:][same]


def components(mask: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Component label per cell of ``mask`` (min cell index of the component), -1 outside."""
    sel = mask[a] & mask[b]
    aa, bb = a[sel], b[sel]
    lab = np.arange(mask.size)
    while True:
        old = lab.copy()
        m = np.minimum(lab[aa], lab[bb])
        np.minimum.at(lab, aa, m)
        np.minimum.at(lab, bb, m)
        lab = lab[lab]
        lab = lab[lab]
        if np.array_equal(lab, old):
            return np.where(mask, lab, -1)


def grow(seed: np.ndarray, allowed: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    reg = seed.copy()
    while True:
        add = np.zeros_like(reg)
        add[b[reg[a] & allowed[b] & ~reg[b]]] = True
        add[a[reg[b] & allowed[a] & ~reg[a]]] = True
        if not add.any():
            return reg
        reg |= add


def delineate(layers: dict, area: np.ndarray, adjacency, dz: dict | None = None,
              radius: dict | None = None) -> tuple[np.ndarray, dict]:
    """Wetland id per original triangle (0 none, 1 Basai, 2 Najafgarh) and a diagnostics dict.

    ``layers``: per-triangle arrays ``centroids`` (n, 2), ``lulc``, ``water`` (bool: mapped water or
    lulc 1/4), ``building_fraction``, ``road`` (bool), ``terrain_m`` and ``valid`` (bool, MCG limit).
    """
    dz = {**DZ_M, **(dz or {})}
    radius = {**SEED_RADIUS_M, **(radius or {})}
    a, b = adjacency
    c, lu, bf = layers["centroids"], layers["lulc"], layers["building_fraction"]
    z = np.asarray(layers["terrain_m"], dtype=np.float64)
    road, valid = layers["road"], layers["valid"]
    open_ = (lu != 7) & (bf < 0.25) & ~road
    water = components(layers["water"] & (bf < 0.5), a, b)
    out = np.zeros(lu.shape, dtype=np.int8)
    diag = {}
    for name, centres in CENTRES.items():
        d = np.min([np.hypot(c[:, 0] - x, c[:, 1] - y) for x, y in centres], axis=0)
        labs = [int(L) for L in np.unique(water[(d < radius[name]) & (water >= 0)])
                if area[water == L].sum() >= MIN_SEED_AREA_M2]
        seed = np.isin(water, labs)
        reg = np.zeros_like(seed)
        z_ref = float(np.median(z[seed])) if seed.any() else float("nan")
        if seed.any():
            reg |= grow(seed, open_ & (z <= z_ref + dz[name]) & (d < radius[name] + 500.0), a, b)
        low_seed = None
        if name == "Basai":
            cand = np.flatnonzero(open_ & (d < 300.0))
            low_seed = int(cand[np.argmin(z[cand])])
            s = np.zeros_like(seed)
            s[low_seed] = True
            reg |= grow(s, open_ & (z <= z[low_seed] + dz[name]) & (d < radius[name]), a, b)
        reg &= out == 0
        out[reg] = WETLAND_ID[name]
        diag[name] = {
            "reference_centres_utm43n": centres,
            "seed_radius_m": radius[name], "dz_m": dz[name], "z_ref_m": z_ref,
            "low_ground_seed_cell": low_seed,
            "low_ground_seed_z_m": None if low_seed is None else float(z[low_seed]),
            "water_seed_components": len(labs),
            "water_seed_area_km2": float(area[seed].sum() / 1e6),
            "area_km2": float(area[reg].sum() / 1e6),
            "area_outside_mcg_valid_domain_km2": float(area[reg & ~valid].sum() / 1e6),
            "cells": int(reg.sum()),
            "area_by_lulc_km2": {int(u): float(area[reg & (lu == u)].sum() / 1e6) for u in np.unique(lu[reg])},
            "terrain_m_p5_p50_p95": [float(v) for v in np.percentile(z[reg], [5, 50, 95])] if reg.any() else None,
        }
    return out, diag


def sensitivity(layers, area, adjacency) -> dict:
    """Areas (km2) under alternative growth tolerances and seed radii."""
    res = {}
    for dzb, dzn in ((0.0, 0.0), (0.5, 0.0), (0.5, 0.5), (1.0, 1.0)):
        w, d = delineate(layers, area, adjacency, dz={"Basai": dzb, "Najafgarh": dzn})
        res[f"dz_basai{dzb}_najafgarh{dzn}"] = {k: v["area_km2"] for k, v in d.items()}
    for rb, rn in ((1000.0, 2000.0), (2500.0, 4000.0)):
        w, d = delineate(layers, area, adjacency, radius={"Basai": rb, "Najafgarh": rn})
        res[f"radius_basai{rb:.0f}_najafgarh{rn:.0f}"] = {k: v["area_km2"] for k, v in d.items()}
    return res


def to_geojson(mesh, wetland_id: np.ndarray, path) -> None:  # mesh: the production mesh npz
    """Dissolved wetland polygons (union of member triangles), EPSG:32643."""
    import json

    import shapely

    feats = []
    xy, tri = mesh["nodes_world"], mesh["triangles"]
    for name, k in WETLAND_ID.items():
        cells = np.flatnonzero(wetland_id == k)
        if cells.size == 0:
            continue
        polys = shapely.polygons(xy[tri[cells]])
        geom = shapely.union_all(shapely.buffer(polys, 0.01)).simplify(0.5)
        feats.append({"type": "Feature", "properties": {"name": name, "wetland_id": k,
                                                         "area_km2": float(geom.area / 1e6)},
                      "geometry": json.loads(shapely.to_geojson(geom))})
    path.write_text(json.dumps({"type": "FeatureCollection", "crs": {"type": "name", "properties": {
        "name": "urn:ogc:def:crs:EPSG::32643"}}, "features": feats}))
