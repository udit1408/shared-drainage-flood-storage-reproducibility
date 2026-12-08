"""Zone sets and level groups for the X-ROT mesh (output only; 7 Nov 2026). Writes derived/rotterdam/:

    zone_lines_xrot.npz   zone_buurt, zone_wijk, zone_polder, zone_armA (one id per mesh triangle, -1 = none)
    level_groups_xrot.npz group (one id per mesh triangle, -1 = none), names
    zones_xrot.json       id -> code / name tables and the rules below

    PYTHONPATH=case python case/rotterdam_zones.py

Rules (fixed before any run; terrain and maps only, no model output):
- buurt / wijk: CBS wijk- en buurtkaart 2026 (all municipalities), rasterised on the case grid (cell centre).
- polder: the peilgebied id of the case (static.npz polder_id); boezem peilgebieden are zones too.
- armA (local scoring area of arm A, declared now): 0 = the arm-A storage cells; 1 = the local area, i.e. cells within
  LOCAL_M of a storage cell that lie in a polder holding a storage cell (water drains inside its polder to its pump,
  so these are the cells that can reach the storage); 2 = the ring, every other cell within RING_M of a storage cell.
- level groups: group 0 = the water cells of the -0.43 m NAP Schieland boezem ("boezem"); then one group per other
  peilgebied (polders, and boezem peilgebieden at another level) = that polder's water (class 1)
  cells ("polder:<code>"). Level = area-weighted mean water surface of the wet cells (h > 0.01 m) of the group.
Mesh order as case/mesh.py: domain pixel k (row-major) -> triangles 2k, 2k+1.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import Grid, derived, inputs, load_city  # noqa: E402

LOCAL_M = 1000.0
RING_M = 2000.0


def main():
    import rasterio.features
    from scipy.ndimage import distance_transform_edt
    from shapely.geometry import shape
    from shapely.ops import unary_union
    c = load_city("rotterdam")
    d = derived(c)
    st = np.load(d / "static.npz")
    g = json.loads(str(st["grid"]))
    grid = Grid(g["crs"], g["x0"], g["y1"], g["cell"], g["nx"], g["ny"])
    dom, cls, pid, boz = st["domain"], st["cls"], st["polder_id"], st["boezem"]
    rr, cc = np.nonzero(dom)
    tri = lambda a: np.repeat(np.asarray(a, np.int64), 2)   # noqa: E731  pixel value -> its two triangles

    bu = json.loads((inputs(c, "projects_2026-11") / "cbs_buurten" / "cbs_buurten_2026_rd_bbox_000.geojson").read_text())
    feats = [f for f in bu["features"] if f["geometry"]]
    bcodes = [(f["properties"]["bu_code"], f["properties"]["bu_naam"], f["properties"]["gm_naam"]) for f in feats]
    bid = rasterio.features.rasterize([(shape(f["geometry"]), i + 1) for i, f in enumerate(feats)], out_shape=dom.shape,
                                      transform=grid.transform, fill=0, dtype="int32").astype(np.int64) - 1
    wk = {}
    for f in feats:
        p = f["properties"]
        wk.setdefault((p["wk_code"], p["wk_naam"], p["gm_naam"]), []).append(shape(f["geometry"]))
    wkeys = list(wk)
    wid = rasterio.features.rasterize([(unary_union(v), i + 1) for i, v in enumerate(wk.values())], out_shape=dom.shape,
                                      transform=grid.transform, fill=0, dtype="int32").astype(np.int64) - 1

    store = np.zeros(dom.size, bool)
    store[np.load(d / "arm_A_cells.npy")] = True
    store = store.reshape(dom.shape)
    dist = distance_transform_edt(~store) * g["cell"]
    pol_store = np.unique(pid[store & (pid >= 0)])
    armA = np.full(dom.shape, -1, np.int64)
    armA[(dist <= RING_M) & dom] = 2
    armA[(dist <= LOCAL_M) & dom & np.isin(pid, pol_store)] = 1
    armA[store] = 0

    zones = {k: tri(v[rr, cc]) for k, v in (("zone_buurt", bid), ("zone_wijk", wid), ("zone_polder", pid.astype(np.int64)),
                                            ("zone_armA", armA))}
    np.savez_compressed(d / "zone_lines_xrot.npz", **zones)

    pg = {q["id"]: q for q in json.loads((d / "peilgebieden.json").read_text())}
    water = cls[rr, cc] == 1
    grp = np.full(rr.size, -1, np.int64)
    main = boz[rr, cc] & (np.abs(st["target_level"][rr, cc] - (-0.43)) < 1e-3)
    grp[water & main] = 0
    names = ["boezem"]
    for q_id in sorted(np.unique(pid[rr, cc][water & ~main])):
        if q_id <= 0:
            continue
        grp[water & ~main & (pid[rr, cc] == q_id)] = len(names)
        names.append(f"polder:{pg[int(q_id)]['code']}" if int(q_id) in pg else f"polder:{int(q_id)}")
    np.savez_compressed(d / "level_groups_xrot.npz", group=tri(grp), names=np.array(names))

    info = {"rules": __doc__.split("\n\n")[2], "local_m": LOCAL_M, "ring_m": RING_M,
            "buurt": {i: list(v) for i, v in enumerate(bcodes)}, "wijk": {i: list(v) for i, v in enumerate(wkeys)},
            "counts_triangles": {k: {"zones": int(np.unique(v[v >= 0]).size), "cells_in_zone": int((v >= 0).sum())}
                                 for k, v in zones.items()},
            "armA_triangles": {"storage": int((zones["zone_armA"] == 0).sum()), "local": int((zones["zone_armA"] == 1).sum()),
                               "ring": int((zones["zone_armA"] == 2).sum())},
            "armA_polders": [int(x) for x in pol_store], "level_groups": len(names)}
    (d / "zones_xrot.json").write_text(json.dumps(info, indent=1))
    print(json.dumps({k: v for k, v in info.items() if k not in ("buurt", "wijk", "rules")}, indent=1))


if __name__ == "__main__":
    main()
