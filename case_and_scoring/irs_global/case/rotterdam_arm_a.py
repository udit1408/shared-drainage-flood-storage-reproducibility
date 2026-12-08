"""Arm A for Rotterdam X-ROT (6 Nov 2026): stylised district storage (water squares / under-street storage), written as
the static variant derived/rotterdam/static_XROT-A.npz.

    PYTHONPATH=case python case/rotterdam_arm_a.py

Rules (terrain only, fixed before any run; no model output is used):
- District: the CBS wijk of the municipality of Rotterdam, inside the X-ROT domain, whose built-up cells have the
  smallest median freeboard (ground minus polder target level, m). It is the wijk where rain has least room to
  collect before the street floods.
- Storage: VOLUME_M3 in total, as cells lowered by DEPTH_M: the lowest open (not water, not built-up majority) cells of
  that wijk, i.e. squares, parks and verges where water squares are built. If the wijk has too few open cells, the
  lowest built-up cells complete the volume (under-street storage).
- Stylised: sized after Rotterdam's water-square programme (Benthemplein about 1,700 m3, Museumpark garage 10,000 m3),
  scaled up to a district so that the arm is not below the model's resolution.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import derived, inputs, load_city  # noqa: E402

VOLUME_M3 = 50_000.0
DEPTH_M = 0.5


def main():
    import rasterio.features
    from shapely.geometry import shape
    from shapely.ops import unary_union
    c = load_city("rotterdam")
    d = derived(c)
    st = dict(np.load(d / "static.npz"))
    g = json.loads(str(st["grid"]))
    from common import Grid
    grid = Grid(g["crs"], g["x0"], g["y1"], g["cell"], g["nx"], g["ny"])
    dom, cls, bed, tgt = st["domain"], st["cls"], st["z_bed"].astype(np.float64), st["target_level"].astype(np.float64)
    bu = json.loads((inputs(c, "projects_2026-11") / "cbs_buurten" / "cbs_buurten_2026_rd_bbox_000.geojson").read_text())
    wk = {}
    for f in bu["features"]:
        p = f["properties"]
        if p.get("gm_naam") == "Rotterdam" and f["geometry"]:
            wk.setdefault((p["wk_code"], p["wk_naam"]), []).append(shape(f["geometry"]))
    shapes = [(unary_union(v), i + 1) for i, v in enumerate(wk.values())]
    keys = list(wk)
    wid = rasterio.features.rasterize(shapes, out_shape=dom.shape, transform=grid.transform, fill=0, dtype="int32")
    fb = bed - tgt
    rows = []
    for i, kk in enumerate(keys):
        m = dom & (wid == i + 1) & (cls == 2)
        if m.sum() >= 250:                          # at least 10 ha built-up inside the domain
            rows.append((float(np.median(fb[m])), kk, int(m.sum())))
    rows.sort()
    fbm, (code, name), nb = rows[0]
    n_need = int(np.ceil(VOLUME_M3 / (DEPTH_M * g["cell"] ** 2)))
    inw = dom & (wid == keys.index((code, name)) + 1)
    open_ = inw & (cls != 1) & (cls != 2)
    order = lambda m: np.flatnonzero(m.ravel())[np.argsort(fb.ravel()[m.ravel()], kind="stable")]   # noqa: E731
    pick = order(open_)[:n_need]
    if pick.size < n_need:
        pick = np.concatenate([pick, order(inw & (cls == 2))[:n_need - pick.size]])
    z = st["z_bed"].ravel().copy()
    z[pick] -= DEPTH_M
    st["z_bed"] = z.reshape(dom.shape).astype(np.float32)
    np.savez_compressed(d / "static_XROT-A.npz", **st)
    np.save(d / "arm_A_cells.npy", pick)
    info = {"rules": __doc__.split("\n\n")[2], "wijk_code": code, "wijk_name": name,
            "median_builtup_freeboard_m": fbm, "builtup_cells_in_domain": nb,
            "ranking_first5": [{"wijk": r[1][1], "median_freeboard_m": round(r[0], 2)} for r in rows[:5]],
            "cells": int(pick.size), "open_cells_used": int(min(pick.size, int(open_.sum()))),
            "depth_m": DEPTH_M, "storage_m3": float(pick.size * DEPTH_M * g["cell"] ** 2),
            "storage_area_ha": float(pick.size * g["cell"] ** 2 / 1e4)}
    (d / "arm_A.json").write_text(json.dumps(info, indent=1))
    print(json.dumps(info, indent=1))


if __name__ == "__main__":
    main()
