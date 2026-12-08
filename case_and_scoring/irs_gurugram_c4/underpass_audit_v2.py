"""Audit for burn v2 (25 Oct 2026, PREREGISTRATION.md A4): ways with a negative layer that pass under a trunk/motorway.

    python case/underpass_audit_v2.py   -> derived/underpass/negative_layer_audit.json

Every way in inputs/osm/gurugram_underpasses_osm.json with layer < 0 is tested against the trunk/motorway (and their
links) of inputs/osm/osm_roads_mcg_for_road_relative_lowland.geojson. "Passes under" = the way intersects such a road
AND has at least 10 m of its length on each side of it (the way minus a 10 m buffer of the crossed road leaves two or
more pieces of >= 10 m). Ways that merely end at the road edge do not pass under it. Output: each negative-layer way
with its highway tag, whether burn v1 kept it, whether it passes under, and the DTM profile range along it. Also
checks the two Naharpur Rupa ways named by the coordinating session (OSM 948060834, 947622263).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import rasterio
import shapely
from pyproj import Transformer

import underpass as up

REPO = Path(__file__).resolve().parents[1]
T = Transformer.from_crs(4326, 32643, always_xy=True)
Ti = Transformer.from_crs(32643, 4326, always_xy=True)
BIG = {"trunk", "motorway", "trunk_link", "motorway_link"}


def L(coords):
    x, y = T.transform([c[0] for c in coords], [c[1] for c in coords])
    return shapely.LineString(list(zip(x, y)))


def main() -> None:
    els = json.loads(up.OSM.read_text())["elements"]
    kept_ids = {e["id"] for e in up.select_ways(els)[0]}
    roads = json.loads((REPO / "inputs/osm/osm_roads_mcg_for_road_relative_lowland.geojson").read_text())["features"]
    big = [(L([q[:2] for q in f["geometry"]["coordinates"]]), f["properties"]) for f in roads
           if f["properties"]["highway"] in BIG and f["geometry"]["type"] == "LineString"]
    tree = shapely.STRtree([b[0] for b in big])
    src = rasterio.open(REPO / "inputs/terrain_v73/dtm_1m.tif")
    rows = []
    for e in els:
        t = e.get("tags", {})
        try:
            lay = float(t.get("layer", "0"))
        except ValueError:
            lay = 0.0
        if lay >= 0 and e["id"] not in (948060834, 947622263):
            continue
        ln = L([(g["lon"], g["lat"]) for g in e["geometry"]])
        under = []
        for i in tree.query(ln, predicate="intersects"):
            rest = ln.difference(big[i][0].buffer(10.0))
            parts = [g for g in getattr(rest, "geoms", [rest]) if g.length >= 10.0]
            if len(parts) >= 2:
                under.append(f"{big[i][1]['highway']} {big[i][1]['name'] or ''}".strip())
        near = min(b.distance(ln) for b, _ in big)
        ss = np.linspace(0, ln.length, 25)
        z = np.array([v[0] for v in src.sample([(ln.interpolate(s).x, ln.interpolate(s).y) for s in ss])], float)
        z = z[z > -9000]
        mid = ln.interpolate(0.5, normalized=True)
        lo, la = Ti.transform(mid.x, mid.y)
        rows.append({"osm_id": e["id"], "highway": t.get("highway"), "tunnel": t.get("tunnel"), "layer": t.get("layer"),
                     "name": t.get("name"), "length_m": round(ln.length, 1), "mid_lat_lon": [round(la, 6), round(lo, 6)],
                     "kept_by_v1": e["id"] in kept_ids, "passes_under_trunk_motorway": sorted(set(under)),
                     "distance_to_nearest_trunk_motorway_m": round(near, 1),
                     "dtm_range_along_m": [round(float(z.min()), 2), round(float(z.max()), 2)] if z.size else None})
    missed = [r for r in rows if r["passes_under_trunk_motorway"] and not r["kept_by_v1"]]
    out = {"rule": __doc__, "n_negative_layer_ways": len(rows), "missed_by_v1_passing_under": missed,
           "naharpur_ways": [r for r in rows if r["osm_id"] in (948060834, 947622263)], "ways": rows}
    p = REPO / "derived/underpass/negative_layer_audit.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k not in ("ways", "rule")}, indent=1))


if __name__ == "__main__":
    main()
