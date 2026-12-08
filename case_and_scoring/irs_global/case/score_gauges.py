"""Houston Harvey stage hydrographs at USGS gauges (29 Oct 2026). Complements score_hwm_wse.py (peaks at HWMs).

    PROJ_NETWORK=ON PROJ_USER_WRITABLE_DIRECTORY=inputs/houston/geoid_cache python -I case/score_gauges.py <run> <city> [static-tag]

Rules (written before scoring):
- Gauges: USGS continuous gage height (00065) in inputs/houston/validation/usgs_gauges_harvey; every gauge used has
  datum 0.00 ft NAVD88 (monitoring_locations.json), so stage = NAVD88 elevation; converted to EGM2008 with PROJ as the HWMs.
- Model stage at a gauge, hourly from snapshot_depth.npz: max(bed + depth) over wet (>= 0.05 m) channel/water (class 1)
  cells within 100 m of the gauge (the gauge sits on the bridge over the channel); NaN if none is wet.
- Observed stage: hourly value nearest each model hour (within 30 min). Scored over the hours the run covers.
- Per gauge: peak stage error (model peak - observed peak over the run's hours, m), peak-time error (h), RMSE and bias of
  the hourly stage, and whether the observed peak falls inside the run window.
Writes derived/<city>/gauges_<run>.json.
"""

from __future__ import annotations

import datetime as dt
import json
import sys
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import derived, inputs, load_city, to_utm  # noqa: E402

GAUGES = ["08073600", "08073700", "08074000", "08074500", "08074540", "08074598"]
WET_M, R_G = 0.05, 100.0


def main():
    from pyproj import Transformer
    run, c = sys.argv[1], load_city(sys.argv[2])
    d = derived(c)
    rd = d / "runs" / run
    st = np.load(d / f"static{sys.argv[3] if len(sys.argv) > 3 else ''}.npz")
    g = json.loads(str(st["grid"]))
    cells = np.load(rd / "cells.npz")
    bed, cls = cells["bed"].astype(float), cells["classes"]
    r_, c_ = np.divmod(cells["pixel"], g["nx"])
    cent = np.column_stack([g["x0"] + (c_ + 0.5) * g["cell"], g["y1"] - (r_ + 0.5) * g["cell"]])
    tree = cKDTree(cent)
    snaps = np.load(rd / "snapshot_depth.npz")
    keys = sorted(snaps.files, key=lambda k: int(k[1:]))
    hours = np.array([int(k[1:]) for k in keys], float)
    ev = json.loads((d / "events" / "ev20170825.json").read_text())
    t_ev = dt.datetime.fromisoformat(ev["window_ist"][0])
    gd = inputs(c, "validation") / "usgs_gauges_harvey"
    locs = {f["id"].split("-")[1]: f for f in json.load(open(gd / "monitoring_locations.json"))["features"]}
    geo = Transformer.from_crs("EPSG:4326+5703", "EPSG:4326+3855", always_xy=True)
    t = to_utm(c)
    out = {"run": run, "hours": [float(hours.min()), float(hours.max())], "gauges": {}}
    for gid in GAUGES:
        f = gd / f"cont_{gid}_00065.json"
        loc = locs[gid]
        if not f.exists() or loc["properties"].get("vertical_datum") != "NAVD88" or float(loc["properties"]["altitude"]) != 0.0:
            continue
        lon, lat = loc["geometry"]["coordinates"]
        x, y = t.transform(lon, lat)
        idx = [i for i in tree.query_ball_point([x, y], R_G) if cls[i] == 1]
        if not idx:
            out["gauges"][gid] = {"name": loc["properties"]["monitoring_location_name"], "note": "outside domain / no channel cell"}
            continue
        off = geo.transform(lon, lat, 0.0)[2]
        pts = [(dt.datetime.fromisoformat(p["properties"]["time"]), float(p["properties"]["value"]))
               for p in json.load(open(f))["features"] if p["properties"]["value"] not in (None, "")]
        th = np.array([(a - t_ev).total_seconds() / 3600 for a, _ in pts])
        ov = np.array([v for _, v in pts]) * 0.3048 + off
        obs = np.full(hours.size, np.nan)
        for k, hh in enumerate(hours):
            j = int(np.argmin(np.abs(th - hh)))
            if abs(th[j] - hh) <= 0.5:
                obs[k] = ov[j]
        mod = np.full(hours.size, np.nan)
        for k, key in enumerate(keys):
            h = snaps[key][idx].astype(float)
            w = h >= WET_M
            if w.any():
                mod[k] = float(np.max(bed[idx][w] + h[w]))
        ok = np.isfinite(obs) & np.isfinite(mod)
        inwin = (th >= hours.min()) & (th <= hours.max())
        po_all = th[int(np.nanargmax(ov))]
        e = mod[ok] - obs[ok]
        out["gauges"][gid] = {
            "name": loc["properties"]["monitoring_location_name"], "channel_cells": len(idx),
            "navd88_to_egm08_m": off, "hours_scored": int(ok.sum()),
            "obs_peak_m": float(np.nanmax(obs)), "model_peak_m": float(np.nanmax(mod)) if np.isfinite(mod).any() else None,
            "peak_error_m": float(np.nanmax(mod) - np.nanmax(obs)) if np.isfinite(mod).any() else None,
            "obs_peak_h": float(hours[int(np.nanargmax(obs))]), "model_peak_h": float(hours[int(np.nanargmax(mod))]) if np.isfinite(mod).any() else None,
            "event_obs_peak_h": float(po_all), "event_obs_peak_m": float(ov.max()),
            "event_peak_inside_run": bool(hours.min() <= po_all <= hours.max()),
            "obs_max_in_window_m": float(ov[inwin].max()) if inwin.any() else None,
            "rmse_m": float(np.sqrt(np.mean(e ** 2))) if e.size else None, "bias_m": float(e.mean()) if e.size else None,
            "series": {"hour": hours.tolist(), "obs_m": [None if not np.isfinite(v) else round(float(v), 3) for v in obs],
                       "model_m": [None if not np.isfinite(v) else round(float(v), 3) for v in mod]}}
    (d / f"gauges_{run}.json").write_text(json.dumps(out, indent=1))
    for gid, v in out["gauges"].items():
        print(gid, {k: (round(x, 2) if isinstance(x, float) else x) for k, x in v.items() if k != "series"})


if __name__ == "__main__":
    main()
