"""Shared helpers: city config, the 30 m analysis grid, paths, OSM parsing.

Preparation (prepare.py and the modules it calls) runs in an env with scipy + rasterio + shapely
(Mac: ~/miniconda3/envs/hec-hydrology); simulation (run_city.py) in the FloodAstra+ venv (numpy only on the case side).
"""

from __future__ import annotations

import importlib.util
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
LAB = REPO.parent

DEFAULTS = {
    "cell_m": 30.0,
    "dsm_to_dtm": {"enable": True, "window_px": 5, "max_lowering_m": 6.0},
    "channel_types": ["river", "stream", "canal", "drain"],
    "channel_named_only": False,          # since 2026-10-26: named + unnamed river/stream/canal networks >= 1 km
    "channel_unnamed_types": ["river", "stream", "canal"],
    "channel_unnamed_min_km": 1.0,
    # channel burn rule: depth below the local bank level (5x5 minimum of the DTM), m, by OSM waterway type
    "channel_depth_m": {"river": 3.0, "canal": 2.0, "stream": 1.5, "drain": 1.5, "tidal_channel": 2.0, "ditch": 1.0},
    # default widths when OSM has no width tag (m); a channel is one cell wide unless width > 1.5 cells
    "channel_width_m": {"river": 30.0, "canal": 12.0, "stream": 8.0, "drain": 5.0, "tidal_channel": 20.0, "ditch": 3.0},
    "urban": {"builtup_frac": 0.3, "window_m": 990.0, "buffer_m": 1000.0},
    "catchment_max_km": 10.0,
    "strip_km": 3.0,
    "max_cells": 1.5e6,
    "hand_drain_km2": 1.0,
    "land_perimeter": "outflow",
    "initial_fill": True,
    "receiver": {"classes": [95, 90, 30, 60, 40], "hand_max_m": 5.0, "max_dist_m": 1000.0,
                 "min_patch_m2": 5.0e4, "deepen_m": 1.0},
    # S2 wall: crest = max(bank bed + height, boundary design level + freeboard); since 2026-10-26 with one-way
    # flap-gated outlets (one 600 x 600 mm outlet, Cd 0.6, per 30 m wall edge; land -> channel only)
    "wall": {"rule": "bank_plus", "height_m": 2.0, "freeboard_m": 0.5, "urban_builtup_frac": 0.3, "urban_window_m": 510.0,
             "flap_gates": True, "outlet": {"opening_m": 0.6, "width_m": 0.6, "cd": 0.6}},
    # Manning n by WorldCover class (Chow 1959 / common 2D practice); built-up as rough urban surface
    "manning_by_wc": {10: 0.10, 20: 0.07, 30: 0.04, 40: 0.04, 50: 0.06, 60: 0.03, 70: 0.03, 80: 0.03,
                      90: 0.05, 95: 0.08, 100: 0.035},
    "channel_n": 0.035,
    "storm_hours": 12.0,
    "run_hours": 18.0,
    "storm_scales": [0.5, 1.0, 1.5, 2.0],
    "irs_threshold_m": 0.05,
}

WC_NAMES = {10: "tree cover", 20: "shrubland", 30: "grassland", 40: "cropland", 50: "built-up", 60: "bare/sparse",
            70: "snow/ice", 80: "permanent water", 90: "herbaceous wetland", 95: "mangroves", 100: "moss/lichen"}
# IRS receptor classes (same numbering as the Surat case: 0 designated receiver, 1 water, 2 built-up = donor,
# 3-5 non-designated)
CLASS_NAMES = {0: "Designated receiver", 1: "Water / channel", 2: "Built-up (donor)", 3: "Cropland",
               4: "Vegetated (tree, shrub, grass, wetland not designated)", 5: "Bare or sparse"}
N_CLASSES = 6
NONDESIGNATED = [3, 4, 5]


def load_city(name: str) -> dict:
    spec = importlib.util.spec_from_file_location(name, REPO / "cities" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    c = json.loads(json.dumps(DEFAULTS))           # deep copy
    for k, v in mod.CITY.items():
        if isinstance(v, dict) and isinstance(c.get(k), dict):
            c[k] = {**c[k], **v}
        else:
            c[k] = v
    return c


def inputs(c: dict, source: str) -> Path:
    return REPO / "inputs" / c.get("inputs_from", c["name"]) / source        # nested windows share the parent inputs


def derived(c: dict) -> Path:
    p = REPO / "derived" / c["name"]
    p.mkdir(parents=True, exist_ok=True)
    return p


@dataclass
class Grid:
    crs: int
    x0: float          # west edge
    y1: float          # north edge
    cell: float
    nx: int
    ny: int

    @property
    def transform(self):
        from rasterio.transform import from_origin
        return from_origin(self.x0, self.y1, self.cell, self.cell)

    def centres(self):
        x = self.x0 + (np.arange(self.nx) + 0.5) * self.cell
        y = self.y1 - (np.arange(self.ny) + 0.5) * self.cell
        return np.meshgrid(x, y)

    def rowcol(self, x, y):
        return (np.floor((self.y1 - np.asarray(y)) / self.cell).astype(int),
                np.floor((np.asarray(x) - self.x0) / self.cell).astype(int))

    def to_dict(self):
        return {"crs": self.crs, "x0": self.x0, "y1": self.y1, "cell": self.cell, "nx": self.nx, "ny": self.ny}


def city_grid(c: dict) -> Grid:
    from pyproj import Transformer

    t = Transformer.from_crs(4326, c["crs"], always_xy=True)
    lo0, la0, lo1, la1 = c["bbox_ll"]
    xs, ys = t.transform([lo0, lo1, lo0, lo1], [la0, la0, la1, la1])
    s = c["cell_m"]
    x0, x1 = np.floor(min(xs) / s) * s, np.ceil(max(xs) / s) * s
    y0, y1 = np.floor(min(ys) / s) * s, np.ceil(max(ys) / s) * s
    return Grid(c["crs"], float(x0), float(y1), s, int(round((x1 - x0) / s)), int(round((y1 - y0) / s)))


def to_utm(c: dict):
    try:
        from pyproj import Transformer
        return Transformer.from_crs(4326, c["crs"], always_xy=True)
    except ImportError:                       # runtime hosts without pyproj (DGX venv)
        return _UTM(c["crs"])


class _UTM:
    """WGS84 -> UTM (EPSG 326zz / 327zz), Krueger series as in Snyder 1987 (mm-level within a zone)."""

    def __init__(self, epsg: int):
        self.zone, self.south = epsg % 100, epsg // 100 == 327

    def transform(self, lon, lat):
        lon, lat = np.asarray(lon, float), np.asarray(lat, float)
        a, f, k0 = 6378137.0, 1 / 298.257223563, 0.9996
        e2 = f * (2 - f)
        ep2 = e2 / (1 - e2)
        lon0 = np.radians((self.zone - 1) * 6 - 180 + 3)
        phi, lam = np.radians(lat), np.radians(lon)
        N = a / np.sqrt(1 - e2 * np.sin(phi) ** 2)
        T, C = np.tan(phi) ** 2, ep2 * np.cos(phi) ** 2
        A = np.cos(phi) * (lam - lon0)
        M = a * ((1 - e2 / 4 - 3 * e2 ** 2 / 64 - 5 * e2 ** 3 / 256) * phi
                 - (3 * e2 / 8 + 3 * e2 ** 2 / 32 + 45 * e2 ** 3 / 1024) * np.sin(2 * phi)
                 + (15 * e2 ** 2 / 256 + 45 * e2 ** 3 / 1024) * np.sin(4 * phi) - (35 * e2 ** 3 / 3072) * np.sin(6 * phi))
        x = k0 * N * (A + (1 - T + C) * A ** 3 / 6 + (5 - 18 * T + T ** 2 + 72 * C - 58 * ep2) * A ** 5 / 120) + 500000.0
        y = k0 * (M + N * np.tan(phi) * (A ** 2 / 2 + (5 - T + 9 * C + 4 * C ** 2) * A ** 4 / 24
                                         + (61 - 58 * T + T ** 2 + 600 * C - 330 * ep2) * A ** 6 / 720))
        if self.south:
            y = y + 10000000.0
        return (float(x), float(y)) if np.ndim(x) == 0 else (x, y)


# ------------------------------------------------------------------ OSM
def osm_features(c: dict) -> dict:
    """Waterway lines, water polygons and dyke lines from the Overpass JSON, in the city CRS (shapely)."""
    import shapely
    from shapely.ops import polygonize, unary_union

    data = json.loads((inputs(c, "osm") / "osm_water.json").read_text())
    t = to_utm(c)

    def line(geom):
        lon = [p["lon"] for p in geom]
        lat = [p["lat"] for p in geom]
        x, y = t.transform(lon, lat)
        return np.column_stack([x, y])

    ways, polys, dykes = [], [], []
    for e in data["elements"]:
        tags = e.get("tags", {})
        if e["type"] == "way" and "geometry" in e:
            xy = line(e["geometry"])
            if len(xy) < 2:
                continue
            ww = tags.get("waterway")
            if ww in ("river", "stream", "canal", "drain", "ditch", "tidal_channel"):
                ways.append({"id": e["id"], "type": ww, "name": tags.get("name:en") or tags.get("name") or "",
                             "name_local": _names(tags), "width": tags.get("width"),
                             "geom": shapely.LineString(xy)})
            if tags.get("man_made") == "dyke" or tags.get("embankment") == "yes" or tags.get("dyke") == "yes":
                dykes.append({"id": e["id"], "name": tags.get("name", ""), "geom": shapely.LineString(xy)})
            closed = len(xy) >= 4 and np.allclose(xy[0], xy[-1])
            if closed and (tags.get("natural") == "water" or "water" in tags or ww == "riverbank"):
                p = shapely.Polygon(xy).buffer(0)
                if not p.is_empty:
                    polys.append({"id": e["id"], "water": tags.get("water", ww or "water"),
                                  "name": _names(tags), "geom": p})
        elif e["type"] == "relation" and tags.get("natural") == "water":
            outer = [shapely.LineString(line(m["geometry"])) for m in e.get("members", [])
                     if m.get("role") == "outer" and "geometry" in m and len(m["geometry"]) >= 2]
            inner = [shapely.LineString(line(m["geometry"])) for m in e.get("members", [])
                     if m.get("role") == "inner" and "geometry" in m and len(m["geometry"]) >= 2]
            po = unary_union(list(polygonize(unary_union(outer)))) if outer else None
            if po is None or po.is_empty:
                continue
            if inner:
                pi = unary_union(list(polygonize(unary_union(inner))))
                po = po.difference(pi)
            polys.append({"id": e["id"], "water": tags.get("water", "water"),
                          "name": _names(tags), "geom": po.buffer(0)})
    return {"ways": ways, "polys": polys, "dykes": dykes}


def _names(tags: dict) -> str:
    """All name tags of an OSM element joined (name, name:en, name:bn, ..., alt_name, old_name)."""
    return " | ".join(v for k, v in tags.items() if k == "name" or k.startswith("name:") or k in ("alt_name", "old_name"))


def name_match(name: str, wanted, aliases: dict | None = None) -> str | None:
    """First wanted river whose name or any alias occurs in the OSM name string (case-insensitive)."""
    n = name.lower().replace("-", " ")
    for w in wanted:
        for a in [w] + list((aliases or {}).get(w, [])):
            if a.lower() in n:
                return w
    return None
