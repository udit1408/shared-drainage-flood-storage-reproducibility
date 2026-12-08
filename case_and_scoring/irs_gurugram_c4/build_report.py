"""Build diagnostics: scenario definitions, receptor-class areas, wetlands vs trunk legs and boundaries.

    python case/build_report.py   # -> derived/build_gurugram.json, derived/wetlands/west_wetlands.geojson
"""

from __future__ import annotations

import _engine  # noqa: F401

import json

import numpy as np
import pandas as pd
import shapely

import gurugram_case as gc
import wetlands as wl


def main() -> None:
    st = gc.static_layers()
    mesh = np.load(gc.INP / "mesh/citywide_anuga_mesh_arrays.npz")
    out_dir = gc.DER / "wetlands"
    out_dir.mkdir(parents=True, exist_ok=True)
    gpath = out_dir / "west_wetlands.geojson"
    wl.to_geojson(mesh, st["wet_id"], gpath)
    wet = {f["properties"]["name"]: shapely.geometry.shape(f["geometry"]) for f in json.loads(gpath.read_text())["features"]}

    cases = {s: gc.build(s) for s in ("B", "S2", "S3")}
    b = cases["B"]
    a = b.cell_area
    classes = {gc.CLASS_NAMES[k]: {"total": float(a[b.classes == k].sum() / 1e6),
                                   "MCG": float(a[(b.classes == k) & (b.jurisdiction == 0)].sum() / 1e6),
                                   "outside_MCG": float(a[(b.classes == k) & (b.jurisdiction == 1)].sum() / 1e6)}
               for k in gc.CLASS_NAMES}

    # trunk legs and outfalls relative to the wetlands
    legs = {f["properties"]["trunk_id"]: shapely.geometry.shape(f["geometry"])
            for f in json.loads((gc.INP / "drainage/trunk_drain_legs.geojson").read_text())["features"]}
    f4 = json.loads((gc.INP / "drainage/leg4_provisional_alignment_public_osm_utm43n.geojson").read_text())["features"]
    leg4_pts = {f["properties"]["point_id"]: shapely.geometry.shape(f["geometry"]) for f in f4 if f["geometry"]["type"] == "Point"}
    term = pd.read_csv(gc.INP / "drainage/main_leg_discharge_points.csv")
    tw = pd.read_csv(gc.INP / "drainage/outfall_tailwater_table.csv")
    z = st["z_mean"]
    cent = mesh["centroids_world"]
    import shapely as sh
    tree = sh.STRtree(sh.points(cent))

    def zat(p):
        return float(z[tree.query_nearest(p)[0]])

    leg_rows = {}
    for r in term.itertuples():
        p = shapely.Point(r.x_utm43n, r.y_utm43n)
        g = legs[r.trunk_id]
        ends = [shapely.Point(c) for c in (list(g.geoms[0].coords)[0], list(g.geoms[-1].coords)[-1])] \
            if g.geom_type == "MultiLineString" else [shapely.Point(g.coords[0]), shapely.Point(g.coords[-1])]
        far = max(ends, key=lambda e: e.distance(p))
        leg_rows[r.trunk_id] = {
            "terminal_xy": [r.x_utm43n, r.y_utm43n], "terminal_terrain_v73_m": zat(p),
            "upstream_end_terrain_v73_m": zat(far),
            "distance_terminal_to_wetland_m": {k: float(w.distance(p)) for k, w in wet.items()},
            "terminal_inside_wetland": {k: bool(w.contains(p)) for k, w in wet.items()},
            "leg_length_inside_wetland_m": {k: float(g.intersection(w).length) for k, w in wet.items()},
            "tailwater_m": {row.tailwater_case: row.tailwater_surface_m for row in tw[tw.trunk_id == r.trunk_id].itertuples()},
        }
    leg_rows["TRUNK-LEG-4"] = {"provisional_points_distance_to_wetland_m": {
        pid: {k: float(w.distance(p)) for k, w in wet.items()} for pid, p in leg4_pts.items()},
        "note": "public report: Leg 4 discharges to Leg 3 near sectors 74-75"}
    so = pd.read_csv(gc.INP / "drainage/source_listed_outfalls.csv")
    src_out = {r.outfall_id: {k: float(w.distance(shapely.Point(r.x_utm43n, r.y_utm43n))) for k, w in wet.items()}
               for r in so.itertuples()}
    po = pd.read_csv(gc.INP / "drainage/probable_outfalls.csv")
    pdist = np.array([[w.distance(shapely.Point(x, y)) for w in wet.values()] for x, y in zip(po.x_utm43n, po.y_utm43n)])
    probable = {k: {"within_500m": int((pdist[:, i] <= 500).sum()), "within_2km": int((pdist[:, i] <= 2000).sum()),
                    "total": int(len(po))} for i, k in enumerate(wet)}

    # boundaries vs the wetlands
    valid = st["valid"]
    area = st["area"]
    nj = st["wet_id"] == 2
    boundary = {
        "production": "outflow boundary code on all mesh boundary edges; in v2_final no active cell touches the outer "
                      "mesh boundary, so outflow occurs only at 5,482 interior mesh holes (232 km of edges); edges to "
                      "inactive cells (incl. the MCG-limit edge) are walls in the engine",
        "najafgarh_wetland_area_km2": float(area[nj].sum() / 1e6),
        "najafgarh_outside_mcg_limit_km2": float(area[nj & ~valid].sum() / 1e6),
        "najafgarh_inside_production_active_km2": float(area[nj & (np.load(gc.INP / "production/gpu_triangular_alpha_outputs.npz")["active_surface_mask"] > 0)].sum() / 1e6),
        "najafgarh_terrain_v73_p5_p50_p95_m": [float(v) for v in np.percentile(z[nj], [5, 50, 95])],
        "this_case": "outflow (free, outflow-only) on the domain perimeter where the neighbour is outside the MCG limit "
                     "and not activated; the Najafgarh wetland cells outside the limit are activated, so the perimeter "
                     "lies on the wetland's outer edge there; holes and inactive buildings are walls",
    }
    rep = {"options": gc.options(), "static_meta": st["meta"], "class_area_km2": classes,
           "domain_area_km2": float(a.sum() / 1e6), "cells": int(a.size),
           "scenarios": {s: c.changes for s, c in cases.items()}, "rain": b.meta.get("rain"),
           "infiltration": b.meta.get("infiltration"), "external_inflow": b.meta.get("external_inflow"),
           "wetlands_vs_drains": {"trunk_legs": leg_rows, "source_listed_outfalls_distance_m": src_out,
                                  "probable_outfalls": probable},
           "boundaries_vs_wetlands": boundary}
    (gc.DER / "build_gurugram.json").write_text(json.dumps(rep, indent=1, default=float))
    print(json.dumps({k: rep[k] for k in ("class_area_km2", "wetlands_vs_drains", "boundaries_vs_wetlands")}, indent=1, default=float))


if __name__ == "__main__":
    main()
