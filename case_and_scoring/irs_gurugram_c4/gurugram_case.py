"""Gurugram IRS case for FloodAstra+ R1.3: 2D-only pilot on the production adaptive mesh.

Paper-side code (FloodAstra+ ADR-0003). All inputs come from inputs/ (copied read-only, see
inputs/PROVENANCE.md); scenario-independent layers are cached in derived/static_*.npz.

Scenarios (Surat analogue):
  B : today's surface.
  S2: conveyance upgrade on the trunk-leg corridors (Legs 1-3, Leg 3 = Badshahpur drain; Leg 4
      provisional): Manning n = LINED_N, storage porosity 1, edges inside the corridor fully open,
      no infiltration on corridor cells, optional bed lowering CORRIDOR_LOWER_M.
  S3: S2 + designated receivers deepened: west wetlands (Basai, Najafgarh side) by WETLAND_DEPTH_M
      (primary), MCG ponds by POND_DEPTH_M and register parks >= PARK_MIN_AREA_M2 by PARK_DEPTH_M
      (secondary). RECEIVERS selects which receiver sub-classes are deepened.
The cell set (domain), classes and jurisdiction are identical in all scenarios.
"""

from __future__ import annotations

import _engine  # noqa: F401  (pins the engine to the R1.3 worktree)

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from floodastra.core.triangular_backend import _orient_triangles_ccw, build_triangular_surface_topology
from floodastra.forcing import SurfaceForcingBuilder, TimeSeries, assign_boundary_code
from floodastra.mesh.edges import build_edges

import wetlands as wl

REPO = Path(__file__).resolve().parents[1]
INP = REPO / "inputs"
DER = REPO / "derived"

# ---------------------------------------------------------------- options (set by run_case.py)
EVENTS = {"107mm3h": ("rain/hyetograph_107mm_3h.csv", 6.0), "133mm12h": ("rain/hyetograph_133mm_12h.csv", 12.0),
          # 2026 storms (coordinating session, 6455c03): IMERG Late timing scaled to the storms.csv gauge totals;
          # run length = hyetograph + drain-down inside the pre-registered window (rain start to 12 h after rain end)
          "G2026_0707": ("rain/hyetograph_G2026_0707.csv", 24.0 + 6.0),
          "G2026_0824": ("rain/hyetograph_G2026_0824.csv", 18.0 + 4.0),
          "G2026_0824r": ("rain/hyetograph_G2026_0824_reportshaped.csv", 18.0 + 4.0),
          # A7 part 2 (26 Oct 2026): same construction (case/imerg_hyetograph.py)
          "G2026_0728": ("rain/hyetograph_G2026_0728.csv", 16.0 + 4.0),
          "G2026_0806": ("rain/hyetograph_G2026_0806.csv", 40.0 + 4.0),
          "G2026_0807": ("rain/hyetograph_G2026_0807.csv", 34.0 + 4.0)}
EVENT = "107mm3h"
SURFACE = "v73"               # v73: v73 1 m DTM, buildings and roads inside the municipal mask | production
OUTSIDE_TERRAIN = "v73context"  # outside the municipal mask: v73 context DTM (FABDEM-derived) | fabdem (production bed)
WETLAND_DEPTH_M = 1.0         # S3 primary receivers (E2-style sweep: --wetland-depth)
POND_DEPTH_M = 1.0            # S3 secondary: ponds (--receiver-depth)
PARK_DEPTH_M = 0.5            # S3 secondary: selected parks (--park-depth)
RECEIVERS = ("wetlands", "ponds", "parks")
PARK_MIN_AREA_M2 = 4000.0     # parks deepened in S3 (about 1 acre and larger)
LINED_N = 0.015
CORRIDOR_LOWER_M = 0.0
INCLUDE_LEG4 = True
CORRIDOR_MIN_HALF_WIDTH_M = 5.0
BOUNDARY = "perimeter_outflow"  # perimeter_outflow | closed | production_holes
INFILTRATION = "production"   # production (guarded Horton + S_max) | off
S_SOIL_MM = 50.0              # soil storage deficit of fully pervious soil (see SOIL_NOTE)
POND_RECHARGE_MMH = 2.0       # production pond recharge rate, applied as constant loss on pond cells
EXTERNAL_INFLOW = True        # production DEM-derived perimeter run-on (107 mm event file)
RAIN_SCALE = 1.0
MANNING_SCALE = 1.0
MIN_CHAR_LENGTH_M = 2.0       # production hydraulic mesh-quality threshold
INACTIVE_BUILDING_FRACTION = 0.95  # v73: cells this built are walls; their roof rain goes to the nearest active cell
RUN_HOURS: float | None = None
# terrain burn layer on the v73 1 m DTM (25 Oct 2026; case/terrain_burn.py). Defaults = "v73 + burn v1".
UNDERPASS_DEPTH_M = 5.5       # OSM vehicular underpasses, depth below the surrounding road level; 0 = off
CULVERTS = "open_box"         # openings through roads at v73 road-drain crossings: open_box | all | off
ROAD_LOWER_M = 0.0            # structural sensitivity: road-presence pixels lowered by this much (1 m raster)
BURN = "v1"                   # burn layer version: v1 (OSM underpasses + culverts) | v2 (v1 + pump-site underpasses, A4)
                              # | v2b (v2 + pit caps, A4 third revision)
UNDERPASS_KERB_M = 0.0        # A4: kerb/retaining wall on the side edges of burned underpasses (edge barrier crest =
                              # max(bed left, bed right) + this, where the ramp depth exceeds it); 0 = off
UNDERPASS_INLETS = False      # A4: drain inlet (1.0 m2 grating) at each burned underpass sag cell (run_case.py)
POCKET_FIX = False            # A4: enclosed cell pockets (no open edge to the rest of the domain or to an outflow
                              # boundary) get no rain; their rain area goes to the nearest connected cell
UNDERPASS_FP: list = []       # set by build(): per burned underpass chain, footprint cells and sag cell
# A5 (exploratory): main drain legs as 1D open channels with bank exchange (case/leg_channels.py)
LEGS = "drain"                # drain: trunk links of the drain network (current) | channel: 1D channels + bank exchange
LEG_INLET_SPACING_M = 30.0    # channel: side inlets along each bank (no local standard found; PI default 30 m)
LEG_INLET_LENGTH_M = 1.0      # channel: opening (weir) length of one side inlet
LEG_WALL_M = 0.3              # channel: bank wall above the bank cell bed (0 = open low bank, continuous exchange)

SOIL_NOTE = ("S_max = S_SOIL_MM x urban factor. S_SOIL_MM = 50 mm: loam effective porosity 0.434 (Rawls et al. 1983) "
             "x 0.3 m root zone x 40 % initial deficit (wet monsoon antecedent) = 52 mm, rounded.")
CLASS_NAMES = {0: "Designated wetland (Basai, Najafgarh side)", 1: "Water bodies", 2: "Built-up",
               3: "Cropland", 4: "Vegetated land (trees, rangeland)", 5: "Bare ground", 6: "Roads",
               7: "Ponds (secondary receivers)", 8: "Parks (secondary receivers)"}
N_CLASSES = 9
JURISDICTION = {0: "MCG limit", 1: "outside MCG limit (unresolved: Gurugram district or Delhi NCT)"}
LEG_HALF_WIDTH = {"TRUNK-LEG-1": 3.0, "TRUNK-LEG-2": 10.5, "TRUNK-LEG-3": 10.05, "TRUNK-LEG-4": 5.625}


def options() -> dict:
    keys = ["EVENT", "SURFACE", "OUTSIDE_TERRAIN", "WETLAND_DEPTH_M", "POND_DEPTH_M", "PARK_DEPTH_M", "RECEIVERS",
            "PARK_MIN_AREA_M2", "LINED_N", "CORRIDOR_LOWER_M", "INCLUDE_LEG4", "CORRIDOR_MIN_HALF_WIDTH_M", "BOUNDARY",
            "INFILTRATION", "S_SOIL_MM", "POND_RECHARGE_MMH", "EXTERNAL_INFLOW", "RAIN_SCALE", "MANNING_SCALE",
            "MIN_CHAR_LENGTH_M", "INACTIVE_BUILDING_FRACTION", "RUN_HOURS", "UNDERPASS_DEPTH_M", "CULVERTS", "ROAD_LOWER_M", "BURN",
            "UNDERPASS_KERB_M", "UNDERPASS_INLETS", "POCKET_FIX", "LEGS", "LEG_INLET_SPACING_M", "LEG_INLET_LENGTH_M",
            "LEG_WALL_M"]
    g = globals()
    return {k: (list(g[k]) if isinstance(g[k], tuple) else g[k]) for k in keys}


def tri_area(xy: np.ndarray, tri: np.ndarray) -> np.ndarray:
    p = xy[tri]
    return 0.5 * np.abs((p[:, 1, 0] - p[:, 0, 0]) * (p[:, 2, 1] - p[:, 0, 1])
                        - (p[:, 2, 0] - p[:, 0, 0]) * (p[:, 1, 1] - p[:, 0, 1]))


# ---------------------------------------------------------------- scenario-independent layers
def _static_key() -> str:
    deps = [SURFACE, OUTSIDE_TERRAIN, INCLUDE_LEG4, CORRIDOR_MIN_HALF_WIDTH_M, MIN_CHAR_LENGTH_M,
            INACTIVE_BUILDING_FRACTION, PARK_MIN_AREA_M2, wl.DZ_M, wl.SEED_RADIUS_M, wl.MIN_SEED_AREA_M2, 4]
    return hashlib.sha1(json.dumps(deps, sort_keys=True, default=str).encode()).hexdigest()[:10]


def _outer_boundary_edges(tri_oriented, edge_nodes, right) -> np.ndarray:
    """True for original mesh boundary edges on the outer loop (False = interior holes)."""
    be = np.flatnonzero(right < 0)
    aa, bb = edge_nodes[be, 0].astype(np.int64), edge_nodes[be, 1].astype(np.int64)
    lab = np.arange(int(tri_oriented.max()) + 1)
    while True:
        old = lab.copy()
        m = np.minimum(lab[aa], lab[bb])
        np.minimum.at(lab, aa, m)
        np.minimum.at(lab, bb, m)
        lab = lab[lab]
        lab = lab[lab]
        if np.array_equal(lab, old):
            break
    loop = lab[aa]
    u, inv = np.unique(loop, return_inverse=True)
    length = np.bincount(inv, weights=np.ones(be.size))
    outer = np.zeros(right.shape, bool)
    outer[be[inv == int(np.argmax(length))]] = True
    return outer


def _corridors(xy, tri) -> dict:
    """Original triangle mask per trunk leg: triangles intersecting the leg buffered by its half width."""
    import shapely

    feats = json.loads((INP / "drainage/trunk_drain_legs.geojson").read_text())["features"]
    legs = {f["properties"]["trunk_id"]: shapely.geometry.shape(f["geometry"]) for f in feats}
    if INCLUDE_LEG4:
        f4 = json.loads((INP / "drainage/leg4_provisional_alignment_public_osm_utm43n.geojson").read_text())["features"]
        legs["TRUNK-LEG-4"] = next(shapely.geometry.shape(f["geometry"]) for f in f4
                                   if f["geometry"]["type"] == "LineString")
    tree = shapely.STRtree(shapely.polygons(xy[tri]))
    out = {}
    for k, g in legs.items():
        hw = max(LEG_HALF_WIDTH[k], CORRIDOR_MIN_HALF_WIDTH_M)
        m = np.zeros(tri.shape[0], bool)
        m[tree.query(g.buffer(hw), predicate="intersects")] = True
        out[k] = m
    return out


def _receiver_polygons():
    """Ponds (114 enabled production structures) and register parks, as shapely polygons (EPSG:32643)."""
    import pandas as pd
    import shapefile
    import shapely

    tab = pd.read_csv(INP / "recharge/surface_recharge_exchange_table.csv")
    tab = tab[tab.structure_type == "pond"]
    rp = shapefile.Reader(str(INP / "receivers/POND_POLY_MCG_LIMIT_AREA.shp"))
    pond_polys = [shapely.force_2d(shapely.geometry.shape(s.__geo_interface__)).buffer(0) for s in rp.shapes()]
    ponds, how = [], []
    for row in tab.itertuples():
        pt = shapely.Point(row.x_m, row.y_m)
        cand = [p for p in pond_polys if p.distance(pt) <= 50.0] if row.source_file.startswith("POND_POLY") else []
        if cand:
            ponds.append(min(cand, key=lambda p: p.distance(pt)))
            how.append("polygon")
        else:
            ponds.append(pt.buffer(float(np.sqrt(max(row.storage_area_m2, 1.0) / np.pi))))
            how.append("point buffered to the production storage area")
    rk = shapefile.Reader(str(INP / "receivers/PARKS_MCG_LIMIT_AREA.shp"))
    parks = [shapely.force_2d(shapely.geometry.shape(s.__geo_interface__)).buffer(0) for s in rk.shapes()]
    return ponds, how, tab, parks


def _cells_in_polygons(polys, centroids, tri_polys_tree, area) -> tuple[np.ndarray, np.ndarray]:
    """Polygon index per original triangle by centroid (-1 none); a polygon without any centroid gets
    the triangle containing its representative point."""
    import shapely

    pts = shapely.points(centroids)
    ptree = shapely.STRtree(pts)
    owner = np.full(centroids.shape[0], -1, np.int64)
    for i, g in enumerate(polys):
        hit = ptree.query(g, predicate="contains")
        if hit.size == 0:
            t = tri_polys_tree.query(g.representative_point(), predicate="within")
            hit = t[:1]
        owner[hit[owner[hit] < 0]] = i
    return owner, np.array([g.area for g in polys])


def static_layers() -> dict:
    """Scenario-independent per-triangle (original index) layers, cached."""
    path = DER / f"static_{_static_key()}.npz"
    if path.exists():
        d = dict(np.load(path, allow_pickle=False))
        d["meta"] = json.loads(str(d["meta"]))
        return d
    import shapely

    m = np.load(INP / "mesh/citywide_anuga_mesh_arrays.npz")
    prod = np.load(INP / "production/gpu_triangular_alpha_outputs.npz")
    xy, tri = m["nodes_world"], m["triangles"].astype(np.int64)
    n = tri.shape[0]
    area = tri_area(xy, tri)
    cent = m["centroids_world"]
    oriented, _ = _orient_triangles_ccw(xy, tri)
    left, right, _nx, _ny, elen, perim, edge_nodes = build_edges(xy, oriented)
    char_len = 2.0 * area / perim
    valid = m["valid_domain_mask"] > 0
    lu = m["lulc_class"].astype(np.int16)
    meta: dict = {}

    t73 = np.load(DER / "terrain_v73_cells.npz") if SURFACE == "v73" else None
    if SURFACE == "v73" and t73 is None:
        raise SystemExit("run case/terrain_v73.py first")
    if SURFACE == "v73":
        muni = t73["n_municipal"] / np.maximum(t73["n_pix"], 1) >= 0.5
        outside_mean = t73["dtm_mean_m"] if OUTSIDE_TERRAIN == "v73context" else m["terrain_elevation_m"]
        outside_min = t73["dtm_min_m"] if OUTSIDE_TERRAIN == "v73context" else m["terrain_elevation_m"]
        z_mean = np.where(muni, t73["dtm_mean_m"], outside_mean)
        z_min = np.where(muni, t73["dtm_min_m"], outside_min)
        bf = np.where(muni, t73["building_frac"], m["building_fraction"]).astype(np.float32)
        road = np.where(muni, t73["road_frac"] >= 0.5, m["road_mask"] > 0)
        water = np.isin(lu, [1, 4]) | (t73["water_frac"] >= 0.5)
        building = bf >= 0.5
        porosity = np.where(muni, np.clip(1.0 - bf, 0.05, 1.0), m["storage_porosity"]).astype(np.float32)
        import terrain_v73 as tv

        eo73 = tv.edge_open_fraction_v73(xy, edge_nodes)
        edge_open = np.where(muni[left], eo73, m["edge_open_fraction"]).astype(np.float32)
        cross = tv.crossing_cells(cent, xy[tri])
        crossing = np.zeros(n, bool)
        crossing[cross[cross >= 0]] = True
        d = t73["dtm_mean_m"] - m["terrain_elevation_m"]
        meta["terrain_v73_minus_production"] = {
            "municipal_median_m": float(np.median(d[muni])), "municipal_p5_m": float(np.percentile(d[muni], 5)),
            "municipal_p95_m": float(np.percentile(d[muni], 95)),
            "municipal_abs_p95_m": float(np.percentile(np.abs(d[muni]), 95)),
            "outside_municipal_median_m": float(np.median(d[~muni])),
            "outside_municipal_p95_m": float(np.percentile(d[~muni], 95)),
            "west_municipal_median_m": float(np.median(d[muni & (cent[:, 0] < 692500) & (cent[:, 1] > 3152000)]))}
        meta["buildings"] = {"production_building_area_km2_in_municipal": float((m["building_fraction"] * area)[muni].sum() / 1e6),
                             "v73_building_area_km2_in_municipal": float((t73["building_frac"] * area)[muni].sum() / 1e6),
                             "production_building_cells": int((m["building_mask"] > 0)[muni].sum()),
                             "v73_building_cells_bf_ge_0.5": int(building[muni].sum()),
                             "cell_agreement": float(((m["building_mask"] > 0) == building)[muni].mean())}
        meta["crossings"] = {"points": int(cross.size), "in_mesh": int((cross >= 0).sum()), "cells": int(crossing.sum())}
    else:
        muni = valid.copy()
        z_mean = z_min = m["terrain_elevation_m"].astype(np.float64)
        bf = m["building_fraction"].astype(np.float32)
        road = m["road_mask"] > 0
        water = np.isin(lu, [1, 4])
        building = m["building_mask"] > 0
        porosity = m["storage_porosity"].astype(np.float32)
        edge_open = m["edge_open_fraction"].astype(np.float32)
        crossing = np.zeros(n, bool)

    # west wetlands (primary designated receivers)
    adj = wl.cell_adjacency(tri)
    layers = {"centroids": cent, "lulc": lu, "water": water, "building_fraction": bf, "road": road,
              "terrain_m": z_mean, "valid": valid}
    wet_id, wdiag = wl.delineate(layers, area, adj)
    meta["wetlands"] = wdiag
    meta["wetland_sensitivity_km2"] = wl.sensitivity(layers, area, adj)

    corr = _corridors(xy, tri)
    corridor = np.zeros(n, bool)
    for v in corr.values():
        corridor |= v
    meta["corridors"] = {k: {"cells": int(v.sum()), "area_km2": float(area[v].sum() / 1e6)} for k, v in corr.items()}

    ponds, how, ptab, parks = _receiver_polygons()
    tree = shapely.STRtree(shapely.polygons(xy[tri]))
    pond_of, pond_area = _cells_in_polygons(ponds, cent, tree, area)
    park_of, park_area = _cells_in_polygons(parks, cent, tree, area)
    meta["ponds"] = {"structures": len(ponds), "geometry": {h: how.count(h) for h in set(how)},
                     "polygon_area_km2": float(pond_area.sum() / 1e6)}
    meta["parks"] = {"polygons": len(parks), "polygon_area_km2": float(park_area.sum() / 1e6),
                     "polygons_ge_min_area": int((park_area >= PARK_MIN_AREA_M2).sum()),
                     "area_ge_min_area_km2": float(park_area[park_area >= PARK_MIN_AREA_M2].sum() / 1e6)}

    # domain (identical in all scenarios)
    # mesh-quality filter as in production: geometric and hydraulic (porosity / open-width) CFL lengths >= 2 m
    w = elen.astype(np.float64) * edge_open
    open_perim = np.bincount(left, weights=w, minlength=n) + np.bincount(right[right >= 0], weights=w[right >= 0], minlength=n)
    hyd_len = np.where(open_perim > 0, 2.0 * area * porosity / np.maximum(open_perim, 1e-12), np.inf)
    ok_geom = (char_len >= MIN_CHAR_LENGTH_M) & (hyd_len >= MIN_CHAR_LENGTH_M)
    meta["quality_filter"] = {"geometric_lt_min_valid": int((valid & (char_len < MIN_CHAR_LENGTH_M)).sum()),
                              "hydraulic_lt_min_valid": int((valid & (hyd_len < MIN_CHAR_LENGTH_M)).sum())}
    if SURFACE == "v73":
        active = valid & ok_geom & (bf < INACTIVE_BUILDING_FRACTION)
    else:
        active = prod["active_surface_mask"] > 0
    extra = ok_geom & ((wet_id > 0) | corridor | (pond_of >= 0) | (park_of >= 0))
    meta["domain"] = {"base_active_cells": int(active.sum()), "added_cells": int((extra & ~active).sum()),
                      "added_outside_valid_km2": float(area[extra & ~active & ~valid].sum() / 1e6)}
    active |= extra

    # bed: mean of 1 m pixels; minimum for channel (trunk-leg corridor) and drain-crossing cells
    use_min = (corridor | crossing) & np.isfinite(z_min)
    bed = np.where(use_min, z_min, z_mean).astype(np.float64)
    meta["bed_rule"] = {"min_cells": int(use_min.sum()), "mean_cells": int((~use_min).sum())}

    # rain factor
    if SURFACE == "v73":
        rain = active.astype(np.float64)
        lost = valid & ~active                     # roofs of fully built cells, slivers
        src = np.flatnonzero(lost)
        acts = np.flatnonzero(active)
        nearest = shapely.STRtree(shapely.points(cent[acts])).query_nearest(shapely.points(cent[src]), all_matches=False)
        np.add.at(rain, acts[nearest[1]], area[src[nearest[0]]] / area[acts[nearest[1]]])
        meta["rain_factor"] = {"rule": "1 on active cells; plan rain of inactive valid cells (fully built, slivers) "
                                       "added to the nearest active cell", "redistributed_area_km2": float(area[src].sum() / 1e6)}
    else:
        rain = np.where(active, m["rainfall_multiplier"], 0.0).astype(np.float64)
        meta["rain_factor"] = {"rule": "production rainfall_multiplier (roof redistribution) on active cells"}
    meta["rain_factor"]["effective_rain_area_km2"] = float((rain * area).sum() / 1e6)

    # Manning (production rule, building class from the chosen building layer)
    imp = m["impervious_fraction"]
    manning = np.where(imp >= 0.75, 0.035, np.where(imp >= 0.25, 0.04, 0.05))
    manning = np.where(road, 0.018, manning)
    manning = np.where(building, 0.08, manning)

    # classes and jurisdiction
    cls = np.full(n, -1, np.int16)
    lulc_cls = np.select([lu == 5, np.isin(lu, [2, 11]), lu == 8], [3, 4, 5], 4)
    lulc_cls = np.where((lu == 7) | building, 2, lulc_cls)
    cls[:] = lulc_cls
    cls[road] = 6
    cls[water] = 1
    cls[park_of >= 0] = 8
    cls[pond_of >= 0] = 7
    cls[wet_id > 0] = 0
    cls[~active] = -1
    juris = np.where(valid, 0, 1).astype(np.int8)
    np.savez_compressed(path, bed=bed, z_mean=z_mean, porosity=porosity, edge_open=edge_open, bf=bf,
                        road=road, building=building, active=active, wet_id=wet_id, corridor=corridor,
                        crossing=crossing, pond_of=pond_of, park_of=park_of, park_area=park_area,
                        pond_area=pond_area, rain=rain, manning=manning.astype(np.float32), cls=cls,
                        juris=juris, valid=valid, muni=muni, area=area,
                        outer_edge=_outer_boundary_edges(oriented, edge_nodes, right),
                        meta=json.dumps(meta, default=float),
                        **{f"corr_{k}": v for k, v in corr.items()})
    return static_layers()


# ---------------------------------------------------------------- case
@dataclass
class GurugramCase:
    scenario: str
    nodes_xy: np.ndarray
    triangles: np.ndarray
    topology_host: object
    forcing: SurfaceForcingBuilder
    h0: np.ndarray
    centroids: np.ndarray
    cell_area: np.ndarray
    element_map: np.ndarray        # original triangle -> case cell (-1 = not in the domain)
    cell_orig: np.ndarray          # case cell -> original triangle
    classes: np.ndarray            # IRS receptor class per case cell (CLASS_NAMES)
    jurisdiction: np.ndarray
    infiltration: object | None
    ext_cells: np.ndarray | None
    ext_times_s: np.ndarray | None
    ext_q: np.ndarray | None       # (n_times, n_receivers) m3/s
    changes: dict = field(default_factory=dict)
    meta: dict = field(default_factory=dict)
    legs: object | None = None     # leg_channels.Legs when LEGS == "channel"


def burned_cells_path() -> Path | None:
    """Per-triangle statistics of the burned 1 m DTM for the current options (built on first use), or None."""
    if UNDERPASS_DEPTH_M <= 0 and CULVERTS == "off" and not ROAD_LOWER_M:
        return None
    import terrain_burn as tb
    import terrain_v73 as tv

    burn = UNDERPASS_DEPTH_M > 0 or CULVERTS != "off"
    name = tb.name_for(UNDERPASS_DEPTH_M, CULVERTS, BURN) if burn else "none"
    out = DER / "terrain" / (f"cells_burn_{name}" + (f"_roadlower{ROAD_LOWER_M:g}m" if ROAD_LOWER_M else "") + ".npz")
    if not out.exists():
        if burn:
            tb.build(UNDERPASS_DEPTH_M, CULVERTS, pits=False, version=BURN)
            p = tb.paths(UNDERPASS_DEPTH_M, CULVERTS, BURN)
            tv.main(p["dtm"], out, ROAD_LOWER_M, p["delta"])
        else:
            tv.main(None, out, ROAD_LOWER_M, None)
    return out


def _burned_bed(st: dict, keep: np.ndarray, area: np.ndarray, porosity: np.ndarray, bed: np.ndarray):
    """Case bed from the burned DTM with the static rule (mean per triangle; minimum for trunk-corridor and
    road-drain-crossing cells). Triangles without pixels, and cells outside the municipal mask when the outside
    terrain is FABDEM, keep the static bed. Domain, classes, wetlands and receivers are those of the unburned build."""
    terrain = {"underpass_depth_m": UNDERPASS_DEPTH_M, "culverts": CULVERTS, "road_lower_m": ROAD_LOWER_M, "burn": BURN}
    path = burned_cells_path()
    if path is None or SURFACE != "v73":
        terrain["bed"] = "v73 (no burn)"
        return bed, terrain
    c = np.load(path)
    use_min = (st["corridor"] | st["crossing"]) & np.isfinite(c["dtm_min_m"])
    bv = np.where(use_min, c["dtm_min_m"], c["dtm_mean_m"])
    ok = (c["n_pix"] > 0) & np.isfinite(bv)
    if OUTSIDE_TERRAIN != "v73context":
        ok &= st["muni"]
    new = np.where(ok, bv, st["bed"])[keep]
    dz = new - st["bed"][keep]
    ch = np.abs(dz) > 1e-6
    terrain.update({"bed": f"v73 + burn ({path.name})", "cells_changed": int(ch.sum()),
                    "cells_lowered_gt_0.1m": int((dz < -0.1).sum()), "cells_lowered_gt_1m": int((dz < -1.0).sum()),
                    "area_changed_km2": float(area[ch].sum() / 1e6),
                    "volume_below_unburned_bed_m3": float(-(np.minimum(dz, 0) * area * porosity).sum()),
                    "max_lowering_m": float(-dz.min()) if dz.size else 0.0,
                    "lowering_p50_p95_of_changed_m": [float(np.percentile(-dz[ch], q)) for q in (50, 95)] if ch.any() else []})
    man = path.parent / f"burn_{path.stem.split('cells_burn_')[1].split('_roadlower')[0]}_manifest.json"
    if man.exists():
        terrain["manifest"] = str(man.relative_to(REPO))
    # S2/S3 changes are applied to this bed afterwards (relative to it)
    return new.astype(np.float64), terrain


def underpass_footprints(cent: np.ndarray, bed: np.ndarray, bed0: np.ndarray) -> list[dict]:
    """Per burned underpass chain (terrain_burn.chain_geoms): case cells whose centroid lies within half the
    carriageway width + 10 m of the chain and whose bed is > 0.3 m below the unburned bed; their along-chain position;
    sag cell = lowest bed among them."""
    import shapely

    import terrain_burn as tb

    out = []
    pts = shapely.points(cent)
    tree = shapely.STRtree(pts)
    lowered = (bed - bed0) < -0.3
    for c in tb.chain_geoms(BURN if BURN != "v1" else "v1", UNDERPASS_DEPTH_M, CULVERTS):
        cand = tree.query(c["line"].buffer(c["width_m"] / 2.0 + 10.0), predicate="intersects")
        cand = cand[lowered[cand]]
        if cand.size == 0:
            continue
        s = shapely.line_locate_point(c["line"], pts[cand])
        sag = int(cand[np.argmin(bed[cand])])
        out.append({**{k: c[k] for k in ("chain", "name", "length_m", "ramp_m")}, "line": c["line"],
                    "cells": cand, "s": s, "sag_cell": sag, "sag_bed_m": float(bed[sag])})
    return out


def underpass_kerb(cent: np.ndarray, bed: np.ndarray, left: np.ndarray, right: np.ndarray):
    """Edge barrier crest on the side edges of the underpass footprints: edges between a footprint cell and a
    non-footprint cell, where the ramp depth d(s) at the edge (s = projection of the mid-point of the two cell
    centroids on the chain) exceeds UNDERPASS_KERB_M; crest = max(bed left, bed right) + UNDERPASS_KERB_M. Ramp ends
    (d(s) <= kerb) stay open, so outside water enters at the ends (or over the kerb when deeper than it)."""
    import shapely

    n_e = left.size
    crest = np.full(n_e, -np.inf, np.float32)
    owner = np.full(bed.size, -1, np.int64)
    for i, f in enumerate(UNDERPASS_FP):
        owner[f["cells"]] = i
    r = np.maximum(right, 0)
    side = (right >= 0) & ((owner[left] >= 0) != (owner[r] >= 0))
    e = np.flatnonzero(side)
    fp = np.where(owner[left[e]] >= 0, owner[left[e]], owner[r[e]])
    mid = 0.5 * (cent[left[e]] + cent[r[e]])
    n_k = 0
    for i, f in enumerate(UNDERPASS_FP):
        k = e[fp == i]
        if k.size == 0:
            continue
        s = shapely.line_locate_point(f["line"], shapely.points(mid[fp == i]))
        L, lr = f["length_m"], f["ramp_m"]
        d = UNDERPASS_DEPTH_M * np.minimum(1.0, np.minimum(s, L - s) / max(lr, 1e-6))
        wall = d > UNDERPASS_KERB_M
        crest[k[wall]] = np.maximum(bed[left[k[wall]]], bed[r[k[wall]]]) + UNDERPASS_KERB_M
        n_k += int(wall.sum())
    return crest, {"kerb_m": UNDERPASS_KERB_M, "side_edges": int(e.size), "edges_with_crest": n_k,
                   "rule": "edge barrier crest = max(bed both sides) + kerb on footprint side edges where d(s) > kerb"}


def pocket_fix(rfac: np.ndarray, area: np.ndarray, cent: np.ndarray, left: np.ndarray, right: np.ndarray,
               edge_open: np.ndarray, out_edges: np.ndarray):
    """Cells connected (through edges with open fraction > 0) neither to the main component nor to an outflow edge
    are enclosed pockets (e.g. a road sliver walled in by building cells): they cannot drain, so rain on them piles up
    (9.9 m at Signature Tower Chowk). Their rain factor is set to 0 and their rain area added to the nearest cell of
    the main component. The cell set is unchanged."""
    import shapely

    n = rfac.size
    parent = np.arange(n)

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    m = (right >= 0) & (edge_open > 0)
    for a, b in zip(left[m].tolist(), right[m].tolist()):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb
    root = np.array([find(i) for i in range(n)])
    labs, size = np.unique(root, return_counts=True)
    main = labs[np.argmax(size)]
    outroot = set(root[left[out_edges]].tolist()) if out_edges.size else set()
    pocket = (root != main) & ~np.isin(root, list(outroot))
    new = rfac.astype(np.float64).copy()
    src, dst = np.flatnonzero(pocket & (rfac > 0)), np.flatnonzero(root == main)
    if src.size:
        near = shapely.STRtree(shapely.points(cent[dst])).query_nearest(shapely.points(cent[src]), all_matches=False)
        np.add.at(new, dst[near[1]], rfac[src[near[0]]] * area[src[near[0]]] / area[dst[near[1]]])
        new[src] = 0.0
    return new, {"pocket_cells": int(pocket.sum()), "pocket_components": int(np.unique(root[pocket]).size),
                 "pocket_area_m2": float(area[pocket].sum()), "rain_area_moved_m2": float((rfac[src] * area[src]).sum()),
                 "rule": pocket_fix.__doc__.split("\n")[0]}


def rain_series() -> tuple[TimeSeries, float]:
    """Hyetograph (blocks of constant intensity) as rate in m/s, and its total depth (mm)."""
    import pandas as pd

    f, _hours = EVENTS[EVENT]
    df = pd.read_csv(INP / f)
    t0, t1, mmh = df["start_min"].to_numpy(float) * 60, df["end_min"].to_numpy(float) * 60, df["intensity_mmhr"].to_numpy(float)
    eps = 1e-3
    ts, vs = [], []
    for a, b, v in zip(t0, t1, mmh):
        ts += [a + (eps if ts else 0.0), b]
        vs += [v, v]
    # TimeSeries holds its endpoint outside the record: explicitly end rain.
    ts.append(float(t1[-1]) + eps)
    vs.append(0.0)
    rate = np.array(vs) * RAIN_SCALE / 1000.0 / 3600.0
    total = float(np.sum((t1 - t0) * mmh) / 3600.0) * RAIN_SCALE
    return TimeSeries(np.array(ts), rate), total


def run_hours() -> float:
    return RUN_HOURS if RUN_HOURS is not None else EVENTS[EVENT][1]


def _external_inflow(element_map: np.ndarray, centroids: np.ndarray, st: dict):
    import pandas as pd

    path=(Path(__file__).resolve().parents[1]/f"{EVENT}_external_inflow.csv" if globals().get("PAPER_EVENT_RUNON",False) else INP/"inflow/external_boundary_inflow_107mm.csv")
    df = pd.read_csv(path,
                     usecols=["inflow_id", "time_s", "q_m3ps", "planned_receiver_cell_index", "receiver_split_index"])
    df["rid"] = df["inflow_id"] + ":" + df["receiver_split_index"].astype(str)
    piv = df.pivot_table(index="time_s", columns="rid", values="q_m3ps", aggfunc="sum").fillna(0.0)
    cell_of = df.drop_duplicates("rid").set_index("rid")["planned_receiver_cell_index"].reindex(piv.columns).to_numpy(int)
    cells = element_map[cell_of]
    miss = cells < 0
    if miss.any():                                   # receiver outside the domain: nearest domain cell
        import shapely

        orig_c = np.load(INP / "mesh/citywide_anuga_mesh_arrays.npz")["centroids_world"][cell_of[miss]]
        nearest = shapely.STRtree(shapely.points(centroids)).query_nearest(shapely.points(orig_c), all_matches=False)
        cells[np.flatnonzero(miss)[nearest[0]]] = nearest[1]
    return cells, piv.index.to_numpy(float), piv.to_numpy(float), int(miss.sum())


def build(scenario: str) -> GurugramCase:
    from floodastra.physics.soil_infiltration import InfiltrationParams

    st = static_layers()
    meta = st["meta"]
    mesh = np.load(INP / "mesh/citywide_anuga_mesh_arrays.npz")
    xy, tri0 = mesh["nodes_world"], mesh["triangles"].astype(np.int64)
    active = st["active"]
    keep = np.flatnonzero(active)
    element_map = np.full(tri0.shape[0], -1, np.int64)
    element_map[keep] = np.arange(keep.size)
    tri = tri0[keep]
    area = st["area"][keep]
    cent = mesh["centroids_world"][keep]
    bed = st["bed"][keep].copy()
    manning = st["manning"][keep].astype(np.float64) * MANNING_SCALE
    porosity = st["porosity"][keep].copy()
    corridor = st["corridor"][keep]
    changes: dict = {"scenario": scenario}

    # terrain fixes (all scenarios): bed re-aggregated from the burned 1 m DTM ("v73 + burn v1", case/terrain_burn.py)
    bed, terrain = _burned_bed(st, keep, area, porosity, bed)
    changes["terrain"] = terrain

    # original edge ids for the subset edges (node-pair keys)
    oriented0, _ = _orient_triangles_ccw(xy, tri0)
    l0, r0, *_rest, en0 = build_edges(xy, oriented0)
    N = xy.shape[0] + 1
    key0 = np.minimum(en0[:, 0], en0[:, 1]).astype(np.int64) * N + np.maximum(en0[:, 0], en0[:, 1])
    order0 = np.argsort(key0)
    oriented, _ = _orient_triangles_ccw(xy, tri)
    left, right, *_r2, en = build_edges(xy, oriented)
    key = np.minimum(en[:, 0], en[:, 1]).astype(np.int64) * N + np.maximum(en[:, 0], en[:, 1])
    orig_edge = order0[np.searchsorted(key0[order0], key)]
    edge_open = st["edge_open"][orig_edge].copy()

    if scenario in ("S2", "S3"):
        inside = corridor[left] & (right >= 0) & corridor[np.maximum(right, 0)]
        manning[corridor] = LINED_N
        porosity[corridor] = 1.0
        edge_open[inside] = 1.0
        bed[corridor] -= CORRIDOR_LOWER_M
        changes["S2_corridor"] = {
            "cells": int(corridor.sum()), "area_km2": float(area[corridor].sum() / 1e6),
            "manning_n": LINED_N, "porosity": 1.0, "edges_opened_to_1": int((inside & (st["edge_open"][orig_edge] < 1.0)).sum()),
            "corridor_edges": int(inside.sum()), "bed_lowered_m": CORRIDOR_LOWER_M, "infiltration": "off on corridor cells",
            "legs": {k[5:]: meta["corridors"][k[5:]] for k in st if k.startswith("corr_")}}
    if scenario == "S3":
        wet = st["wet_id"][keep] > 0
        pond = st["pond_of"][keep] >= 0
        park_of = st["park_of"][keep]
        park_sel = (park_of >= 0) & (st["park_area"][np.maximum(park_of, 0)] >= PARK_MIN_AREA_M2)
        notbld = ~st["building"][keep]
        s3 = {}
        for name, mask, depth in (("wetlands", wet, WETLAND_DEPTH_M), ("ponds", pond & notbld, POND_DEPTH_M),
                                  ("parks", park_sel & notbld & ~pond & ~wet, PARK_DEPTH_M)):
            if name not in RECEIVERS or depth == 0.0:
                continue
            bed[mask] -= depth
            s3[name] = {"cells": int(mask.sum()), "area_km2": float(area[mask].sum() / 1e6), "depth_m": depth,
                        "added_storage_m3": float((area[mask] * porosity[mask]).sum() * depth)}
        changes["S3_receivers"] = s3

    lg = None
    edge_open_pockets = edge_open
    if LEGS == "channel":                          # A5: leg footprint leaves the 2D surface (closed edges)
        import leg_channels as lc

        lg = lc.build_network(dict(np.load(DER / "drains/storm_trunk_network.npz")))
        fp, cell_node = lc.footprint(lg, cent, xy[tri])
        edge_open_pockets = edge_open.copy()       # pockets: cells next to a leg drain into it
        edge_open[fp[left] | ((right >= 0) & fp[np.maximum(right, 0)])] = 0.0
    crest = None
    UNDERPASS_FP.clear()
    if BURN != "v1" or UNDERPASS_KERB_M > 0 or UNDERPASS_INLETS:
        UNDERPASS_FP.extend(underpass_footprints(cent, bed, st["bed"][keep]))
        changes["underpass_footprints"] = {"chains": len(UNDERPASS_FP),
                                           "cells": int(sum(len(f["cells"]) for f in UNDERPASS_FP))}
    if UNDERPASS_KERB_M > 0:
        crest, kinfo = underpass_kerb(cent, bed, left, right)
        changes["underpass_kerb"] = kinfo
    topo = build_triangular_surface_topology(xy, tri, bed_elevation_m=bed, manning_n=manning, boundary_mode="closed",
                                             storage_porosity=porosity, edge_open_fraction=edge_open,
                                             edge_barrier_crest_m=crest)
    # boundary edges of the cell set: perimeter (neighbour outside the MCG domain and not activated) = outflow;
    # interior holes, inactive buildings and filtered slivers = closed.
    bnd = np.flatnonzero(right < 0)
    oe = orig_edge[bnd]
    other = np.where(l0[oe] == keep[left[bnd]], r0[oe], l0[oe])      # original cell across the edge
    is_hole = (other < 0) & ~st["outer_edge"][oe]
    perimeter = ((other >= 0) & ~st["valid"][np.maximum(other, 0)]) | ((other < 0) & st["outer_edge"][oe])
    if BOUNDARY == "perimeter_outflow":
        out_edges = bnd[perimeter]
    elif BOUNDARY == "production_holes":
        out_edges = bnd[is_hole]
    else:
        out_edges = bnd[:0]
    if out_edges.size:
        topo = assign_boundary_code(topo, out_edges, "outflow")
    elen = np.asarray(topo.edge_length_m)
    changes["boundary"] = {"mode": BOUNDARY, "outflow_edges": int(out_edges.size),
                           "outflow_length_km": float(elen[out_edges].sum() / 1e3),
                           "perimeter_edges": int(perimeter.sum()), "hole_edges": int(is_hole.sum()),
                           "closed_edges": int(bnd.size - out_edges.size)}

    rain_ts, depth_mm = rain_series()
    rfac = st["rain"][keep]
    legs = None
    if lg is not None:                             # rain on the footprint falls into the leg (nearest channel node)
        rain_area = np.bincount(cell_node[fp], rfac[fp] * area[fp], lg["xy"].shape[0])
        rfac = np.where(fp, 0.0, rfac)
        en_xy = xy[en]
        elen_h = np.hypot(*(en_xy[:, 0] - en_xy[:, 1]).T)
        pairs, pinfo = lc.bank_pairs(lg, fp, cell_node, cent, bed, left, right, elen_h, LEG_WALL_M,
                                     LEG_INLET_SPACING_M, LEG_INLET_LENGTH_M)
        net = lc.finish(lg, pinfo["ground"])
        g = lg
        real = g["leg"] >= 0
        legs = lc.Legs(net, g["xy"], g["leg"], g["trunk_node"], g["terminal"], fp, cell_node, rain_area, pairs, {})
        legs.info = {"channel_nodes": int(real.sum()), "channel_links": int((g["leg"][g["dn"]] >= 0).sum()),
                     "length_km": float(g["length"][g["leg"][g["dn"]] >= 0].sum() / 1e3),
                     "footprint_cells": int(fp.sum()), "footprint_area_km2": float(area[fp].sum() / 1e6),
                     "channel_plan_area_km2": float((g["length"] * g["lwidth"])[g["leg"][g["dn"]] >= 0].sum() / 1e6),
                     "footprint_rain_area_km2": float(rain_area.sum() / 1e6), "closed_edges": int(
                         (fp[left] | ((right >= 0) & fp[np.maximum(right, 0)])).sum()),
                     "bank_cells": pinfo["bank_cells"], "side_inlets": pinfo["inlets"],
                     "bank_cells_below_invert": pinfo["bank_cells_below_invert"],
                     "bank_cells_below_channel_top_crest_at_top": pinfo["bank_cells_below_channel_top"],
                     "wall_pairs": int((pairs["kind"] == lc.KIND["wall"]).sum()), "per_leg": pinfo["per_leg"],
                     "bank_ground_minus_invert_m_p10_50_90": np.percentile((g["ground"] - g["inv"])[real], [10, 50, 90]).tolist(),
                     "wall_m": LEG_WALL_M, "inlet_spacing_m": LEG_INLET_SPACING_M, "inlet_length_m": LEG_INLET_LENGTH_M,
                     "node_spacing_m": lc.LEG_NODE_SPACING_M, "weir_coefficient_engine": lc.WEIR_COEF,
                     "stretches": "all four legs walled (wall pairs crest = bank bed + LEG_WALL_M) with side inlets; "
                                  "no survey separates open low-bank stretches (LEG_WALL_M = 0 makes every bank open)"}
        changes["legs"] = legs.info
    if POCKET_FIX:
        rfac, pinfo = pocket_fix(rfac, area, cent, left, right, edge_open_pockets, out_edges)
        changes["pocket_fix"] = pinfo
    forcing = SurfaceForcingBuilder(topo, cent, rainfall_mps=rain_ts, rainfall_cell_factor=rfac)
    meta["rain"] = {"event": EVENT, "depth_mm": depth_mm, "hours": run_hours(),
                    "volume_m3": float(depth_mm / 1000.0 * (rfac * area).sum())}

    infil = None
    if INFILTRATION == "production":
        imp = mesh["impervious_fraction"][keep]
        factor = np.clip(1.0 - imp, 0.03, 1.0) * np.clip(1.0 - st["bf"][keep], 0.02, 1.0)
        mmh = 1e-3 / 3600.0
        f0, fc, k = 8.0 * factor * mmh, 2.5 * factor * mmh, np.full(keep.size, 4.0 / 3600.0)
        smax = S_SOIL_MM * 1e-3 * factor
        pond_cells = st["pond_of"][keep] >= 0
        if POND_RECHARGE_MMH > 0:
            f0 = np.where(pond_cells, POND_RECHARGE_MMH * mmh, f0)
            fc = np.where(pond_cells, POND_RECHARGE_MMH * mmh, fc)
            smax = np.where(pond_cells, 10.0, smax)
        if scenario in ("S2", "S3"):
            f0, fc, smax = (np.where(corridor, 0.0, v) for v in (f0, fc, smax))
        infil = InfiltrationParams(f0, fc, k, smax, 0.0)
        meta["infiltration"] = {"rule": "production soil_lulc_guarded Horton (f0 8, fc 2.5 mm/h, k 4/h) x urban factor; "
                                        "S_max = S_SOIL_MM x urban factor; ponds: constant POND_RECHARGE_MMH", "note": SOIL_NOTE,
                                "f0_mean_mmh": float(f0.mean() / mmh), "fc_mean_mmh": float(fc.mean() / mmh),
                                "smax_mean_mm": float(np.mean(np.where(pond_cells, np.nan, smax)[~pond_cells]) * 1e3)}

    ext = (None, None, None)
    if EXTERNAL_INFLOW:
        cells, times, q, moved = _external_inflow(element_map, cent, st)
        if legs is not None and legs.footprint[cells].any():     # run-on landing on a leg footprint: nearest land cell
            import shapely

            land = np.flatnonzero(~legs.footprint)
            bad = legs.footprint[cells]
            near = shapely.STRtree(shapely.points(cent[land])).query_nearest(shapely.points(cent[cells[bad]]), all_matches=False)
            cells = cells.copy()
            cells[np.flatnonzero(bad)[near[0]]] = land[near[1]]
            changes["legs"]["external_inflow_cells_moved_off_footprint"] = int(bad.sum())
        ext = (cells, times, q)
        dt = np.diff(times)
        meta["external_inflow"] = {"receivers": int(cells.size), "moved_to_nearest_domain_cell": moved,
                                   "volume_m3": float(np.sum(0.5 * (q[1:] + q[:-1]).sum(axis=1) * dt)),
                                   "note": "Event-specific rainfall-driven perimeter strips; inherited runoff/lag priors" if globals().get("PAPER_EVENT_RUNON",False) else "file of the 107 mm event; used for both events"}
    case = GurugramCase(scenario, xy, tri, topo, forcing, np.zeros(keep.size), cent, area, element_map, keep,
                        st["cls"][keep].astype(np.int16), st["juris"][keep], infil, *ext, changes=changes, meta=meta,
                        legs=legs)
    return case
