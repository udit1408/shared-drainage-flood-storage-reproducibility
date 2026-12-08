"""Build a FloodAstra+ 2D case (B, S2, S3) for a city from derived/<city>/static.npz (numpy only).

Scenarios (Surat analogue, generic rules):
  B : burned DTM, no walls.
  S2: vertical walls on the bank edges of the urban channel reaches: every mesh edge between an urban-channel cell and
      a non-channel cell gets an edge barrier crest = max(bed both sides) + wall height_m (the engine's
      edge_barrier_crest_m, raised bed in the hydrostatic reconstruction; overtopping is possible above the crest).
      Channel-to-channel edges and channel outfalls on the boundary stay open.
  S3: S2 + designated receiver bed lowered by receiver.deepen_m (1.0 m, as Surat).
Boundaries: banks of the boundary water (rivers or sea) = dirichlet stage; perimeter edges whose cell bed lies below
the boundary design level also = stage (floodplain continuing outside); other perimeter edges = land_perimeter (outflow). Initial state: if initial_fill, cells connected to a stage edge through cells whose bed lies below the local
stage start at that stage (lake at rest), computed once on the B terrain without walls and applied to every scenario
(same antecedent water surface; S3 receivers inside it start 1 m deeper); all other cells dry.
Rain: the design hyetograph (rain_design.json) x storm scale, uniform over the domain; no infiltration (as the Surat
baseline).
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

import _engine  # noqa: F401  (pins FloodAstra+ R1.5)
from floodastra.core.triangular_backend import _orient_triangles_ccw, build_triangular_surface_topology
from floodastra.forcing import StageBoundary, SurfaceForcingBuilder, TimeSeries, assign_boundary_code
from floodastra.mesh.edges import build_edges

import boundary as bnd
from common import CLASS_NAMES, REPO, derived, load_city, to_utm
from mesh import grid_mesh
from rain import hyetograph


@dataclass
class CityCase:
    city: str
    scenario: str
    scale: float
    nodes_xy: np.ndarray
    triangles: np.ndarray
    topology_host: object
    forcing: SurfaceForcingBuilder
    h0: np.ndarray
    centroids: np.ndarray
    cell_area: np.ndarray
    pixel: np.ndarray
    classes: np.ndarray
    people: np.ndarray
    buildings: np.ndarray
    wall_edges: np.ndarray
    wall_sign: np.ndarray
    run_hours: float
    rain_depth_mm: float
    meta: dict = field(default_factory=dict)


def build(city: str, scenario: str, scale: float = 1.0, wall_height: float | None = None,
          deepen: float | None = None, stage_key: str = "level_m", static_tag: str = "", event: str = "",
          drain_capture: float = 0.0) -> CityCase:
    c = load_city(city)
    c["_stage_key"] = stage_key
    d = derived(c)
    st = np.load(d / f"static{static_tag}.npz")
    g = json.loads(str(st["grid"]))
    dom = st["domain"]
    if c["boundary"]["type"] == "river_stage":
        c["_gauge_levels"] = _gauge_levels(c, st, g, stage_key)
    nodes, tris, pix = grid_mesh(dom, g["x0"], g["y1"], g["cell"])
    flat = lambda k: st[k].ravel()[pix]                         # noqa: E731
    bed = flat("z_bed").astype(np.float64)
    cls = flat("cls").astype(np.int16)
    rec = flat("receiver")
    uch = flat("urban_channel")
    ch = flat("channel")
    manning = flat("manning").astype(np.float64)
    meta = {"city": city, "scenario": scenario, "scale": scale, "cells": int(tris.shape[0]),
            "domain_km2": float(dom.sum() * g["cell"] ** 2 / 1e6)}
    dz = c["receiver"]["deepen_m"] if deepen is None else deepen
    if scenario in ("S3", "S4"):
        bed[rec] -= dz
        meta["S3"] = {"receiver_cells": int(rec.sum()), "deepen_m": dz,
                      "receiver_km2": float(rec.sum() * g["cell"] ** 2 / 2 / 1e6),
                      "added_storage_m3": float(rec.sum() * g["cell"] ** 2 / 2 * dz)}
    if scenario == "S4":                         # RECONNECTED: tank-to-tank channels (case/reconnect.py)
        rc = flat("recon_cells")
        iv = flat("recon_inv").astype(np.float64)
        low = rc & (iv < bed)
        bed[low] = iv[low]
        meta["S4"] = {"channel_cells": int(rc.sum()), "lowered_cells": int(low.sum())}

    oriented, _ = _orient_triangles_ccw(nodes, tris)
    left, right, nx_, ny_, elen, _perim, en = build_edges(nodes, oriented)
    interior = right >= 0
    r = np.where(interior, right, 0)
    # candidate wall edges (all scenarios: used as a flux line in B too)
    wl = interior & ((uch[left] & ~ch[r]) | (uch[r] & ~ch[left]))
    wall_edges = np.flatnonzero(wl)
    wall_sign = np.where(uch[left[wall_edges]], 1.0, -1.0)      # + = channel -> land
    crest = None
    h_wall = c["wall"]["height_m"] if wall_height is None else wall_height
    if scenario in ("S2", "S3", "S4"):
        # crest = max(bank bed + height, design boundary level at the wall + freeboard): a wall never sits below the
        # river stage / spring-tide peak that backs up the channel from its outfall
        emid_w = 0.5 * (nodes[en[wall_edges, 0]] + nodes[en[wall_edges, 1]])
        lvl = _boundary_peak(c, emid_w)
        fb = c["wall"].get("freeboard_m", 0.5)
        crest = np.full(left.size, -np.inf, np.float32)
        base = np.maximum(bed[left[wall_edges]], bed[r[wall_edges]]) + h_wall
        crest[wall_edges] = np.maximum(base, lvl + fb)
        meta["S2"] = {"wall_edges": int(wall_edges.size), "wall_length_km": float(elen[wall_edges].sum() / 1e3),
                      "height_m": h_wall, "freeboard_m": fb,
                      "edges_set_by_boundary_level": int((lvl + fb > base).sum()),
                      "crest_above_bank_m_p50_p90": [float(np.percentile(crest[wall_edges] - base + h_wall, q)) for q in (50, 90)],
                      "rule": "crest = max(max(bed both sides) + height, boundary design level + freeboard) on "
                              "urban-channel bank edges"}

    bkw = {}
    if c.get("building_porosity") or os.environ.get("IRS_BUILDING_POROSITY") == "1":   # A49: env switch for the three cities
        # building footprints as storage porosity, edge open fractions derived from it (Gurugram practice). Needs the
        # R1.6.1 engine: R1.5's blocked-face pressure with edge open fractions is the bug fixed in R1.6.1.
        if "R1.6.1" not in str(_engine.ENGINE_SRC) and os.environ.get("IRS_BUILDING_POROSITY") != "1":   # A49: R1.9 contains the R1.6.1 fix
            raise SystemExit("building_porosity needs FLOODASTRA_SRC = the R1.6.1 release tree")
        bf = np.clip(flat("barea").astype(np.float64) / g["cell"] ** 2, 0.0, 1.0)
        bkw = {"storage_porosity": np.clip(1.0 - bf, 0.05, 1.0).astype(np.float32),
               "derive_edge_open_fraction_from_storage": True}
        meta["buildings"] = {"rule": "porosity = clip(1 - footprint share, 0.05, 1); edge open fraction from storage",
                             "mean_porosity": float(bkw["storage_porosity"].mean()),
                             "cells_porosity_le_0.1": int((bkw["storage_porosity"] <= 0.1).sum())}
    topo = build_triangular_surface_topology(nodes, tris, bed_elevation_m=bed, manning_n=manning,
                                             boundary_mode="closed", edge_barrier_crest_m=crest, **bkw)
    cent = nodes[tris].mean(axis=1)
    area = np.asarray(topo.cell_area_m2, np.float64)

    # boundary edges: what lies outside?
    bnd_e = np.flatnonzero(~interior)
    mid = 0.5 * (nodes[en[bnd_e, 0]] + nodes[en[bnd_e, 1]])
    nrm = np.column_stack([np.asarray(topo.edge_normal_x)[bnd_e], np.asarray(topo.edge_normal_y)[bnd_e]])
    out = mid + nrm * g["cell"] * 0.5
    orow = np.floor((g["y1"] - out[:, 1]) / g["cell"]).astype(int)
    ocol = np.floor((out[:, 0] - g["x0"]) / g["cell"]).astype(int)
    inside = (orow >= 0) & (orow < g["ny"]) & (ocol >= 0) & (ocol < g["nx"])
    is_water = np.zeros(bnd_e.size, bool)
    is_water[inside] = st["bwater"][orow[inside], ocol[inside]]
    # land perimeter edges whose cell lies below the boundary design level (floodplain continuing outside the domain at
    # that level) also take the stage; an outflow edge there would drain the river-filled floodplain
    n_low = 0
    if c.get("low_perimeter_as_stage", True):
        low = ~is_water & (bed[left[bnd_e]] < _boundary_peak(c, mid))
        n_low = int(low.sum())
        is_water |= low
    stage_e = bnd_e[is_water]
    land_e = bnd_e[~is_water]
    b = c["boundary"]
    # existing walls along the boundary water (city option boundary.walled_reaches, cited crest levels; part of B):
    # bank edges inside a reach's lon/lat box whose design stage lies below the cited crest are closed (the wall is
    # never overtopped by a constant stage below its crest; land drains through the other boundary edges only)
    walled = np.zeros(stage_e.size, bool)
    if b.get("walled_reaches"):
        em = 0.5 * (nodes[en[stage_e, 0]] + nodes[en[stage_e, 1]])
        lvl_e = _boundary_peak(c, em)
        t_ = to_utm(c)
        for wr in b["walled_reaches"]:
            lo0, la0, lo1, la1 = wr["bbox_ll"]
            xs, ys = t_.transform([lo0, lo1], [la0, la1])
            ins = (em[:, 0] >= min(xs)) & (em[:, 0] <= max(xs)) & (em[:, 1] >= min(ys)) & (em[:, 1] <= max(ys))
            walled |= ins & (lvl_e < wr["crest_m"])
        meta["walled_reaches"] = {"edges_closed": int(walled.sum()),
                                  "length_km": float(elen[stage_e[walled]].sum() / 1e3),
                                  "reaches": [{k: v for k, v in wr.items()} for wr in b["walled_reaches"]]}
        stage_e = stage_e[~walled]
    hours = float(c["run_hours"])
    t_peak = c["storm_hours"] * 3600.0 / 2.0
    stage_bounds, inflows = [], []
    if b["type"] == "none":
        cell_stage = np.full(cent.shape[0], -np.inf)
        meta["boundary"] = {"type": "none", "stage_edges": int(stage_e.size)}
    elif b["type"] == "nested":
        stage_e, stage_bounds, meta["boundary"] = _nested_stage(c, g, nodes, en, land_e, bed, left)
        if b.get("inflows"):
            inflows, in_e, meta["inflows"] = _gauge_inflows(c, g, nodes, en, land_e, cls, left, event, bed)
            stage_bounds = [StageBoundary(np.setdiff1d(sb.edge_ids, in_e), sb.level, sb.name) for sb in stage_bounds]
            stage_bounds = [sb for sb in stage_bounds if sb.edge_ids.size]
            stage_e = np.setdiff1d(stage_e, in_e)
            land_e = np.setdiff1d(land_e, in_e)            # inflow edges: closed walls, the gauge Q enters as a source
        if b.get("edge_stage"):
            es_e, es_b, meta["edge_stage"] = _edge_stage(c, g, nodes, en, np.setdiff1d(land_e, stage_e), bed, left, event)
            stage_bounds = stage_bounds + es_b
            stage_e = np.concatenate([stage_e, es_e])
        land_e = np.setdiff1d(land_e, stage_e)
        cell_stage = np.full(cent.shape[0], -np.inf)
    elif b["type"] == "river_stage":
        t = to_utm(c)
        gxy = np.array([t.transform(*v["ll"]) for v in b["gauges"].values()])
        glev = np.array(c["_gauge_levels"])
        emid = 0.5 * (nodes[en[stage_e, 0]] + nodes[en[stage_e, 1]])
        lev = bnd.idw_stage(emid, gxy, glev)
        key = np.round(lev, 2)
        for v in np.unique(key):
            stage_bounds.append(StageBoundary(stage_e[key == v], TimeSeries.constant(float(v)), f"stage_{v:.2f}"))
        cell_stage = bnd.idw_stage(cent, gxy, glev)
        meta["boundary"] = {**bnd.describe(b, stage_key), "stage_key": stage_key,
                            "gauge_levels_used_m": dict(zip(b["gauges"], [round(v, 3) for v in glev])),
                            "stage_edges": int(stage_e.size),
                            "stage_length_km": float(elen[stage_e].sum() / 1e3),
                            "edge_stage_min_max_m": [float(lev.min()), float(lev.max())]}
    else:
        tt, eta = bnd.tide_series(b, t_peak, hours * 3600.0)
        emid = 0.5 * (nodes[en[stage_e, 0]] + nodes[en[stage_e, 1]])
        zone_e, zone_c = _zones(c, emid), _zones(c, cent)
        tide_e = stage_e[zone_e < 0]
        stage_bounds.append(StageBoundary(tide_e, TimeSeries(tt, eta), "tide"))
        cell_stage = np.full(cent.shape[0], float(np.interp(0.0, tt, eta)))
        zinfo = []
        for k, z in enumerate(b.get("stage_zones", [])):
            ze = stage_e[zone_e == k]
            if ze.size:
                stage_bounds.append(StageBoundary(ze, TimeSeries.constant(float(z["level_m"])), z["name"]))
            cell_stage[zone_c == k] = float(z["level_m"])
            zinfo.append({"name": z["name"], "level_m": z["level_m"], "edges": int(ze.size)})
        meta["boundary"] = {**bnd.describe(b), "stage_edges": int(stage_e.size), "tide_edges": int(tide_e.size),
                            "stage_zones": zinfo, "peak_s": t_peak,
                            "level_range_m": [float(eta.min()), float(eta.max())]}
    topo = assign_boundary_code(topo, stage_e, "dirichlet_stage")
    if c["land_perimeter"] != "closed" and land_e.size:
        topo = assign_boundary_code(topo, land_e, c["land_perimeter"])
    meta["boundary"].update({"land_perimeter": c["land_perimeter"], "land_edges": int(land_e.size),
                             "perimeter_edges_below_level_set_to_stage": n_low,
                             "land_length_km": float(elen[land_e].sum() / 1e3)})

    rd = json.loads((d / "rain_design.json").read_text())
    depth = rd["design_depth_mm"] * scale
    t0, t1, mmh = hyetograph(depth, c["storm_hours"])
    ev = None
    if event:                                    # observed event storm (case/event_rain.py): blocks from t = 0
        ev = json.loads((d / "events" / f"{event}.json").read_text())
        t0, t1, mmh = np.array(ev["block_start_s"]), np.array(ev["block_end_s"]), np.array(ev["mm_h"]) * scale
        depth = float(np.sum(mmh * (t1 - t0) / 3600.0))
        hours = float(ev["run_hours"])
    ts, vs = [], []
    for a_, b_, v in zip(t0, t1, mmh):
        ts += [a_ + (1e-3 if ts else 0.0), b_]
        vs += [v, v]
    ts += [b_ + 1.0, hours * 3600.0 + 3600.0]
    vs += [0.0, 0.0]
    rain = TimeSeries(np.array(ts), np.array(vs) / 1000.0 / 3600.0)
    factor = None
    if drain_capture > 0.0:
        # drain-capture sensitivity (mirrors irs_surat/case/run_case.py drain_capture): on built-up cells the share
        # phi of the rain below drain_capture mm/h (event-total captured share of the hyetograph) is taken off the
        # surface (static rain factor 1 - phi) and delivered, with the same time profile, to the nearest channel cell
        # (burned OSM channel) in proportion to the built-up area each channel cell serves. Volume-conserving:
        # sum(factor x area) = sum(area).
        r_mmh = np.asarray(vs[::2], float)
        dt_b = np.asarray(ts[1::2], float) - np.asarray(ts[0::2], float)
        phi = float((np.minimum(r_mmh, drain_capture) * dt_b).sum() / max((r_mmh * dt_b).sum(), 1e-12))
        built = cls == 2
        chan = np.flatnonzero(ch)
        if chan.size:
            import shapely                      # nearest channel cell (no scipy in the run venv)
            tree = shapely.STRtree(shapely.points(cent[chan]))
            k = tree.query_nearest(shapely.points(cent[built]), all_matches=False)[1]
            served = np.bincount(k, weights=area[built], minlength=chan.size)
            factor = np.ones(cent.shape[0])
            factor[built] = 1.0 - phi
            factor[chan] += phi * served / area[chan]
            meta["drain_capture"] = {"cap_mm_h": drain_capture, "phi": phi,
                                     "builtup_km2": float(area[built].sum() / 1e6),
                                     "receiving_channel_cells": int((served > 0).sum()),
                                     "volume_check_rel": float(np.dot(factor, area) / area.sum() - 1.0)}
    forcing = SurfaceForcingBuilder(topo, cent, rainfall_mps=rain, stage_boundaries=stage_bounds,
                                    rainfall_cell_factor=factor, inflows=inflows)
    if ev is not None:
        meta["event"] = {k: ev[k] for k in ev if k not in ("block_start_s", "block_end_s", "mm_h")}
    meta["rain"] = {"design_depth_mm": rd["design_depth_mm"], "scale": scale, "depth_mm": depth,
                    "volume_m3": float(depth / 1000.0 * area.sum()), "hours": c["storm_hours"],
                    "return_period_yr": rd["storm_sizes"].get(f"x{scale:.1f}", {}).get("return_period_yr"),
                    "hyetograph": rd["hyetograph"], "peak_s": t_peak}

    h0 = np.zeros(tris.shape[0])
    if c["initial_fill"] and stage_e.size:
        # one antecedent state for every scenario: the B water surface at t = 0 (fill on the B terrain, no walls),
        # applied to the scenario's bed (S3 receivers start correspondingly deeper where they lie in that water)
        bed_b = flat("z_bed").astype(np.float64)
        h0_b = _initial_fill(left, right, stage_e, bed_b, cell_stage, np.zeros(left.size, bool), None)
        wet0 = h0_b > 0
        h0 = np.where(wet0, np.maximum(bed_b + h0_b - bed, 0.0), 0.0)
        meta["initial_fill"] = {"cells": int((h0 > 0).sum()), "area_km2": float(area[h0 > 0].sum() / 1e6),
                                "volume_m3": float((h0 * area).sum()),
                                "by_class_km2": {CLASS_NAMES[k]: float(area[(h0 > 0) & (cls == k)].sum() / 1e6)
                                                 for k in CLASS_NAMES}}
    people = flat("people").astype(np.float64) / 2.0
    bld = flat("bcount").astype(np.float64) / 2.0
    run_h = hours
    return CityCase(city, scenario, scale, nodes, tris, topo, forcing, h0, cent, area, pix, cls, people, bld,
                    wall_edges, wall_sign, run_h, depth, meta)


def _gauge_levels(c: dict, st, g: dict, stage_key: str) -> list:
    """Gauge levels of the chosen set; "dem" = median DEM (water surface) of boundary-river pixels within 1 km."""
    t = to_utm(c)
    out = []
    X = g["x0"] + (np.arange(g["nx"]) + 0.5) * g["cell"]
    Y = g["y1"] - (np.arange(g["ny"]) + 0.5) * g["cell"]
    for v in c["boundary"]["gauges"].values():
        lev = v[stage_key]
        if lev == "dem":
            x, y = t.transform(*v["ll"])
            ci = np.flatnonzero(np.abs(X - x) <= 1000.0)
            ri = np.flatnonzero(np.abs(Y - y) <= 1000.0)
            sub = (slice(ri.min(), ri.max() + 1), slice(ci.min(), ci.max() + 1))
            m = st["bwater"][sub]
            z = st["z_dem"][sub][m]
            lev = float(np.median(z)) if z.size else float("nan")
        out.append(float(lev))
    return out


def _nested_stage(c: dict, g: dict, nodes, en, land_e, bed, left):
    """Nested window (c["boundary"]["type"] == "nested"): perimeter edges on the listed sides take the water level of the
    parent run, per segment of segment_m along the side: hourly median of parent bed + depth over the parent cells of
    the segment's outermost parent column/row with depth >= min_parent_depth_m, or >= 0.05 m on parent channel cells
    (a puddle does not set a stage; cold review 29 Oct). A dry segment gets a level 1 m below
    the lowest bed of its edges (no inflow; water may leave). Returns (stage edges, StageBoundary list, meta)."""
    b = c["boundary"]
    pc = load_city(b["parent_city"])
    pd = derived(pc)
    pst = np.load(pd / "static.npz")
    pg = json.loads(str(pst["grid"]))
    rd = pd / "runs" / b["parent_run"]
    pcells = np.load(rd / "cells.npz")
    ppix, pbed, pch = pcells["pixel"], pcells["bed"].astype(np.float64), pcells["classes"] == 1
    sh = json.loads((rd / "summary.json").read_text()).get("snapshot_h", 1.0)
    if abs(float(sh) - 1.0) > 1e-9:
        raise SystemExit(f"parent {rd.name} has snapshot_h {sh}; nesting needs hourly snapshots")
    snaps = np.load(rd / "snapshot_depth.npz")
    keys = sorted(snaps.files, key=lambda k: int(k[1:]))
    hours = np.array([int(k[1:]) for k in keys], float)
    mid = 0.5 * (nodes[en[land_e, 0]] + nodes[en[land_e, 1]])
    x0, y1, cell = g["x0"], g["y1"], g["cell"]
    x1, y0 = x0 + g["nx"] * cell, y1 - g["ny"] * cell
    tol = 0.25 * cell                  # edge midpoints of a side lie on it; corner edges of the other sides at 0.5 cell
    side = {"west": mid[:, 0] < x0 + tol, "east": mid[:, 0] > x1 - tol,
            "south": mid[:, 1] < y0 + tol, "north": mid[:, 1] > y1 - tol}
    # parent cell lookup by parent pixel; the parent column/row just inside each side of the nested window
    pr = np.floor((pg["y1"] - mid[:, 1]) / pg["cell"]).astype(int)
    pcl = np.floor((mid[:, 0] - pg["x0"]) / pg["cell"]).astype(int)
    ppix_e = pr * pg["nx"] + pcl
    order = np.argsort(ppix)
    sp = ppix[order]
    seg_m = float(b.get("segment_m", 200.0))
    hmin = float(b.get("min_parent_depth_m", 0.3))
    out_e, bounds, info, segs = [], [], [], []
    for s in b["edges"]:
        m = np.flatnonzero(side[s])
        along = mid[m, 1] if s in ("west", "east") else mid[m, 0]
        if b.get("segment") == "parent_pixel":
            # 30 Oct diagnostics: one level per parent pixel (the 30 m cell holding the edge). A 200 m median mixed
            # ponded high ground with the channel: at h30 the west segment over Buffalo's south bank took 21.0 m (a
            # rain pond) on an edge with bed 13.45 m beside the parent channel at 16.3 m and imported ~620 m3/s.
            seg = np.unique(ppix_e[m], return_inverse=True)[1]
        else:
            seg = np.floor((along - along.min()) / seg_m).astype(int)
        for k in np.unique(seg):
            e = m[seg == k]
            pp = np.unique(ppix_e[e])
            lo, hi = np.searchsorted(sp, pp, "left"), np.searchsorted(sp, pp, "right")
            cells = np.concatenate([order[a:z] for a, z in zip(lo, hi)]) if pp.size else np.zeros(0, int)
            segs.append((s, k, e, cells))
    allc = np.unique(np.concatenate([q[3] for q in segs])) if segs else np.zeros(0, int)
    H = np.stack([snaps[k][allc].astype(np.float64) for k in keys])           # hours x parent cells on the sides
    for s, k, e, cells in segs:
        floor = float(bed[left[land_e[e]]].min()) - 1.0
        if cells.size:
            h = H[:, np.searchsorted(allc, cells)]
            wet = (h >= hmin) | (pch[cells][None, :] & (h >= 0.05))
            wse = np.where(wet, pbed[cells][None, :] + h, np.nan)
            lev = np.nanmedian(np.where(np.isnan(wse).all(axis=1, keepdims=True), floor, wse), axis=1)
        else:
            lev = np.full(hours.size, floor)
        lev = np.maximum(lev, floor)
        tt = np.concatenate([[0.0], hours * 3600.0])
        bounds.append(StageBoundary(land_e[e], TimeSeries(tt, np.concatenate([[lev[0]], lev])), f"nested_{s}_{k}"))
        out_e.append(land_e[e])
        info.append({"side": s, "segment": int(k), "edges": int(e.size), "parent_cells": int(cells.size),
                     "level_max_m": float(lev.max()), "wet_hours": int((lev > floor + 1e-6).sum())})
    stage_e = np.concatenate(out_e) if out_e else np.zeros(0, int)
    return stage_e, bounds, {"type": "nested", "parent_run": b["parent_run"], "sides": b["edges"], "segment_m": seg_m,
                             "segment": b.get("segment", "segment_m"),
                             "stage_edges": int(stage_e.size), "segments": len(bounds),
                             "wet_segments": sum(1 for i in info if i["wet_hours"]), "per_segment": info}


def _edge_stage(c: dict, g: dict, nodes, en, land_e, zb, left, event: str):
    """Observed stage on the low channel edges of one side (30 Oct 2026; Houston east edge, Buffalo below downtown).
    c["boundary"]["edge_stage"] = {"side", "file" (CSV under inputs/<inputs_from>/, columns time_utc ISO and
    stage_egm2008_m, or the names given by "time_col"/"stage_col"), "near_ll", "radius_m", "valley_m"}: the edges on the side
    within radius_m of near_ll with bed <= (lowest such bed) + valley_m, as one contiguous run around the thalweg edge,
    take the observed stage (times on the model clock); the other edges keep free outflow. Optional "source": keep only
    rows whose source column equals it (long-format files with several gauges)."""
    import datetime as dt
    q = c["boundary"]["edge_stage"]
    ev = json.loads((derived(c) / "events" / f"{event}.json").read_text())
    t_ev = dt.datetime.fromisoformat(ev["window_ist"][0])
    mid = 0.5 * (nodes[en[land_e, 0]] + nodes[en[land_e, 1]])
    x0, y1, cell = g["x0"], g["y1"], g["cell"]
    x1, y0 = x0 + g["nx"] * cell, y1 - g["ny"] * cell
    tol = 0.25 * cell
    side = {"west": mid[:, 0] < x0 + tol, "east": mid[:, 0] > x1 - tol,
            "south": mid[:, 1] < y0 + tol, "north": mid[:, 1] > y1 - tol}[q["side"]]
    t = to_utm(c)
    px, py = t.transform(*q["near_ll"])
    cand = np.flatnonzero(side & (np.hypot(mid[:, 0] - px, mid[:, 1] - py) <= q["radius_m"]))
    ax = 1 if q["side"] in ("west", "east") else 0
    cand = cand[np.argsort(mid[cand, ax])]
    zc = zb[left[land_e[cand]]]
    k = int(np.argmin(zc))
    thr = float(zc[k]) + q["valley_m"]
    lo = k
    while lo > 0 and zc[lo - 1] <= thr:
        lo -= 1
    hi = k
    while hi < cand.size - 1 and zc[hi + 1] <= thr:
        hi += 1
    e = land_e[cand[lo:hi + 1]]
    import csv as _csv
    tc, sc = q.get("time_col", "time_utc"), q.get("stage_col", "stage_egm2008_m")
    rows = list(_csv.DictReader(open(REPO / "inputs" / c.get("inputs_from", c["name"]) / q["file"], newline="")))
    if q.get("source"):
        rows = [r for r in rows if r.get("source") == q["source"]]
    pts = sorted((dt.datetime.fromisoformat(r[tc].replace("Z", "+00:00")), float(r[sc])) for r in rows
                 if r.get(sc) not in (None, "", "nan", "NaN"))
    if q.get("pre_json"):
        # before the CSV starts: the gauge's raw USGS record (ft NAVD88 -> m EGM2008 by pre_offset_m)
        ft = json.loads((REPO / "inputs" / c.get("inputs_from", c["name"]) / q["pre_json"]).read_text())["features"]
        raw = sorted((dt.datetime.fromisoformat(f["properties"]["time"]), float(f["properties"]["value"]) * 0.3048 + q["pre_offset_m"])
                     for f in ft if f["properties"]["value"] not in (None, ""))
        t_first = pts[0][0]
        pts = [p_ for p_ in raw if p_[0] < t_first] + pts
    ts = np.array([(a - t_ev).total_seconds() for a, _ in pts])
    lv = np.array([v for _, v in pts])
    ts, ix = np.unique(ts, return_index=True)
    lv = lv[ix]
    meta = {"side": q["side"], "file": q["file"], "edges": int(e.size), "bed_min_max_m": [float(zb[left[e]].min()), float(zb[left[e]].max())],
            "valley_m": q["valley_m"], "series_h": [float(ts[0] / 3600), float(ts[-1] / 3600)], "level_min_max_m": [float(lv.min()), float(lv.max())]}
    return e, [StageBoundary(e, TimeSeries(ts, lv), f"edge_stage_{q['side']}")], meta


def _gauge_inflows(c: dict, g: dict, nodes, en, land_e, cls, left, event: str, zb):
    """Observed discharge entering a nested window (29 Oct 2026; Houston: Buffalo Bayou below Addicks/Barker, i.e. the
    reservoir releases). For each c["boundary"]["inflows"] item: the perimeter edges on its side within radius_m of near_ll
    whose cell is channel/water (class 1); USGS continuous discharge (ft3/s -> m3/s) from inputs/<inputs_from>/<file>,
    on the model clock (t = 0 at the event window start). The inflow takes every side edge between the outermost
    low channel edges (bed within valley_m of the thalweg) and the low edges between them, closed to the parent stage.
    Options (30 Oct diagnostics; a single "file" item behaves as before):
    - "gauges": [{"gauge", "file"}, ...] instead of "file": the discharges are summed on the union of their time stamps
      (each linearly interpolated, held at its first/last value outside its record), then multiplied by "scale"
      (default 1; e.g. a drainage-area ratio, documented in the city config).
    - "close_m" with "close_radius_m": the whole flooded valley crossing is closed to the parent stage: every side edge
      within close_radius_m of the thalweg edge with bed <= thalweg + close_m. The discharge then enters on the edges of
      that set with bed <= thalweg + valley_m (split by edge length), the rest are closed walls. Without it, a parent
      stage on the floodplain beside the inflow keeps importing the parent's water there.
    Returns (InflowBoundary list, inflow + closed edges, meta)."""
    import datetime as dt
    from floodastra.forcing.sources import InflowBoundary
    ev = json.loads((derived(c) / "events" / f"{event}.json").read_text())
    t_ev = dt.datetime.fromisoformat(ev["window_ist"][0])
    mid = 0.5 * (nodes[en[land_e, 0]] + nodes[en[land_e, 1]])
    x0, y1, cell = g["x0"], g["y1"], g["cell"]
    x1, y0 = x0 + g["nx"] * cell, y1 - g["ny"] * cell
    tol = 0.25 * cell
    side = {"west": mid[:, 0] < x0 + tol, "east": mid[:, 0] > x1 - tol,
            "south": mid[:, 1] < y0 + tol, "north": mid[:, 1] > y1 - tol}
    t = to_utm(c)
    bed_e = lambda e: zb[left[e]]                                      # noqa: E731
    out, edges, meta = [], [], []
    for q in c["boundary"]["inflows"]:
        px, py = t.transform(*q["near_ll"])
        on = side[q["side"]]
        ch = on & (np.hypot(mid[:, 0] - px, mid[:, 1] - py) <= q["radius_m"]) & (cls[left[land_e]] == 1)
        if not ch.any():
            raise SystemExit(f"inflow {q['name']}: no channel edges on the {q['side']} side within {q['radius_m']} m")
        # the whole crossing: every side edge between the outermost channel edges (cold review 29 Oct: a partial
        # crossing left channel edges on parent stage next to the inflow, so released water could leave beside it)
        # low = within valley_m (3 m) of the thalweg; the crossing spans the low channel edges, and the inflow takes
        # every low side edge in that span (channel and its low banks); higher edges there keep the parent stage
        zt = float(zb[left[land_e[ch]]].min())
        # absolute levels (optional) keep the crossing the same when the channel bed changes (static tags)
        lv = q["valley_level_m"] if "valley_level_m" in q else zt + q.get("valley_m", 3.0)
        cl = q["close_level_m"] if "close_level_m" in q else (zt + q["close_m"] if q.get("close_m") is not None else None)
        low = on & (zb[left[land_e]] <= lv)
        ax = 1 if q["side"] in ("west", "east") else 0
        closed = np.zeros(0, int)
        if q.get("channel_only"):
            # 30 Oct (cold review): the discharge enters only on the crossing's channel edges (class 1 = surveyed /
            # burned channel on the static used); the floodplain edges keep the nested parent stage, unless a closed
            # valley span is also given (close_level_m / close_m + close_radius_m): then those are walls
            e = land_e[ch]
            if cl is not None:
                k_t = np.flatnonzero(ch)[np.argmin(zb[left[land_e[ch]]])]
                span = on & (np.abs(mid[:, ax] - mid[k_t, ax]) <= q["close_radius_m"]) & (zb[left[land_e]] <= cl)
                closed = land_e[span & ~ch]
        elif cl is not None:
            k_t = np.flatnonzero(ch)[np.argmin(zb[left[land_e[ch]]])]          # thalweg edge
            span = on & (np.abs(mid[:, ax] - mid[k_t, ax]) <= q["close_radius_m"]) & (zb[left[land_e]] <= cl)
            e = land_e[span & low]
            closed = land_e[span & ~low]
        else:
            lo, hi = mid[ch & low, ax].min(), mid[ch & low, ax].max()
            e = land_e[low & (mid[:, ax] >= lo) & (mid[:, ax] <= hi)]
        root = REPO / "inputs" / c.get("inputs_from", c["name"])
        items = q.get("gauges") or [{"gauge": q["gauge"], "file": q["file"]}]
        series = []
        for it in items:
            ft = json.loads((root / it["file"]).read_text())["features"]
            pts = sorted((dt.datetime.fromisoformat(f["properties"]["time"]), float(f["properties"]["value"])) for f in ft
                         if f["properties"]["value"] not in (None, ""))
            lag = 3600.0 * float(it.get("lag_h", 0.0))                  # routing lag gauge -> crossing
            series.append((np.array([(a - t_ev).total_seconds() + lag for a, _ in pts]), np.array([v for _, v in pts]) * 0.3048 ** 3))
        ts = np.unique(np.concatenate([s_[0] for s_ in series]))
        scale = float(q.get("scale", 1.0))
        qs = scale * np.sum([np.interp(ts, *s_) for s_ in series], axis=0)
        out.append(InflowBoundary(e, TimeSeries(ts, qs), q["name"]))
        edges += [e, closed]
        elen_ = lambda ee: float(np.hypot(*(nodes[en[ee, 0]] - nodes[en[ee, 1]]).T).sum()) if ee.size else 0.0  # noqa: E731
        meta.append({"name": q["name"], "gauge": q.get("gauge", "+".join(it["gauge"] for it in items)),
                     "gauges": [it["gauge"] for it in items], "lags_h": [float(it.get("lag_h", 0.0)) for it in items],
                     "channel_only": bool(q.get("channel_only", False)), "scale": scale, "side": q["side"], "edges": int(e.size),
                     "channel_edges": int(ch.sum()), "bed_min_max_m": [float(bed_e(e).min()), float(bed_e(e).max())],
                     "width_m": elen_(e), "closed_only_edges": int(closed.size), "closed_only_width_m": elen_(closed),
                     "closed_bed_max_m": float(bed_e(closed).max()) if closed.size else None,
                     "q_max_m3s": float(qs.max()), "series_h": [float(ts[0] / 3600), float(ts[-1] / 3600)],
                     "series_h_each": [[float(s_[0][0] / 3600), float(s_[0][-1] / 3600)] for s_ in series]})
    return out, np.concatenate(edges), meta


def _boundary_peak(c: dict, xy: np.ndarray) -> np.ndarray:
    b = c["boundary"]
    if b["type"] in ("none", "nested"):
        return np.full(xy.shape[0], -np.inf)
    if b["type"] == "river_stage":
        t = to_utm(c)
        gxy = np.array([t.transform(*v["ll"]) for v in b["gauges"].values()])
        return bnd.idw_stage(xy, gxy, np.array(c["_gauge_levels"]))
    _, eta = bnd.tide_series(b, 0.0, 3600.0 * 25)
    out = np.full(xy.shape[0], float(eta.max()))
    zone = _zones(c, xy)
    for k, z in enumerate(b.get("stage_zones", [])):
        out[zone == k] = float(z["level_m"])
    return out


def _zones(c: dict, xy: np.ndarray) -> np.ndarray:
    """Index of the boundary stage zone (lon/lat box in the config) each point falls in, -1 for none."""
    out = np.full(xy.shape[0], -1)
    zs = c["boundary"].get("stage_zones", [])
    if not zs:
        return out
    t = to_utm(c)
    for k, z in enumerate(zs):
        lo0, la0, lo1, la1 = z["bbox_ll"]
        xs, ys = t.transform([lo0, lo1], [la0, la1])
        inside = (xy[:, 0] >= min(xs)) & (xy[:, 0] <= max(xs)) & (xy[:, 1] >= min(ys)) & (xy[:, 1] <= max(ys))
        out[inside & (out < 0)] = k
    return out


def _initial_fill(left, right, stage_e, bed, stage, blocked, crest):
    """Cells reachable from a stage edge through cells with bed < local stage; walls block where crest >= stage."""
    n = bed.size
    wet = np.zeros(n, bool)
    seeds = left[stage_e]
    wet[seeds[bed[seeds] < stage[seeds]]] = True
    interior = np.flatnonzero(right >= 0)
    a, b = left[interior], right[interior]
    ok = (bed[a] < stage[a]) & (bed[b] < stage[b])
    if crest is not None:
        ok &= ~(blocked[interior] & (crest[interior] >= np.minimum(stage[a], stage[b])))
    a, b = a[ok], b[ok]
    for _ in range(100000):
        new = np.zeros(n, bool)
        new[b[wet[a] & ~wet[b]]] = True
        new[a[wet[b] & ~wet[a]]] = True
        if not new.any():
            break
        wet |= new
    return np.where(wet, np.maximum(stage - bed, 0.0), 0.0)
