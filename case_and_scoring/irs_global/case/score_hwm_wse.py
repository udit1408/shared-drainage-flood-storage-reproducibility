"""Houston Harvey HWMs scored as water-surface elevation (29 Oct 2026). Complements case/score_global.py (depth50).

    PROJ_NETWORK=ON PROJ_USER_WRITABLE_DIRECTORY=inputs/houston/geoid_cache python -I case/score_hwm_wse.py [run] [city] [static-tag]

Rules (written before scoring; the depth50 rules in score_global.py are unchanged):
- HWMs: STN event 180 (Harvey) in the city bbox, inside the model domain (nearest cell <= 300 m), quality 1-3, elev_ft present,
  vdatum 2 (NAVD88). Height above ground is NOT required (it is only needed for a depth comparison). HWMs within 100 m merged,
  keeping the highest elevation.
- Datum: NAVD88 orthometric height -> EGM2008 (the model bed datum, GLO-30) per mark with PROJ (GEOID18 + EGM2008 grids,
  cdn.proj.org). Feet -> m by 0.3048.
- Model water surface at a mark: the mesh cell nearest the mark among cells within 50 m that are NOT channel/water (class 1);
  if none, the nearest cell. WSE = bed + event-maximum depth. A cell with max depth < 0.05 m is "dry at mark".
  Also reported: the highest WSE among wet (>= 0.05 m) non-channel cells within 50 m ("wet land max"), since the
  nearest cell of a bank mark can be dry ground (added 29 Oct after the cold review; the rule above is unchanged).
- Only marks inside the scored run's domain (nearest cell <= 300 m) are scored; nested windows score their own marks.
- Errors (model - observed WSE, m): median, mean absolute, RMSE, share within +-0.3 m and +-0.5 m; separately for marks wet
  in the model. Diagnostic: observed WSE - model bed (implied depth); < 0 means the mark lies below the model terrain.
Screens (added 29 Oct 2026 AFTER the first scoring, after cold reviews; all sets are reported, unscreened included):
- S1 "no water-surface readings": drop records whose notes or location description identify a measured water surface
  (regex WS_READING: "tape down"/"tape-down", or "measuring from ... to water surface"), i.e. USACE post-event readings
  (e.g. 9 Sept 2017), not peak marks. Applied before the merge. hwm_type 9 is NOT used: it also holds genuine peak marks.
- S2 "consistent": S1 and drop marks lying below a water-surface reading within 100 m, or > 3 m below another S1 record
  within 100 m (compared with all S1 records before the merge; observation-only). On Harvey it flags only 33493 (by 1.5 cm):
  a sensitivity, not the main set.
- S3 sensitivity: S2 without marks within 1 km of a nested boundary edge (the window edge was placed using the parent fit).
error_all_m = S1 set (S0 with HWM_SCREEN=0, files suffixed _S0); error_S2_consistent_m, error_S3_consistent_off_edge_m.
Writes derived/<city>/hwm_wse_<run>[_S0].json and a listing CSV (column screen = deepest screen the mark survives).
"""

from __future__ import annotations

import csv
import json
import os
import re
import sys
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import derived, inputs, load_city, to_utm  # noqa: E402

WET_M, R_MARK, R_DOMAIN, R_MERGE = 0.05, 50.0, 300.0, 100.0
UNSCREENED = os.environ.get("HWM_SCREEN", "1") == "0"
WS_READING = re.compile(r"tape[\s-]?down|measuring from .* to water surface")


def stats(e):
    e = np.asarray(e, float)
    if not len(e):
        return {"n": 0}
    return {"n": int(len(e)), "median": float(np.median(e)), "iqr": [float(np.percentile(e, 25)), float(np.percentile(e, 75))],
            "mean_abs": float(np.abs(e).mean()), "rmse": float(np.sqrt((e ** 2).mean())),
            "within_0.3m": float((np.abs(e) <= 0.3).mean()), "within_0.5m": float((np.abs(e) <= 0.5).mean())}


def main():
    from pyproj import Transformer
    run = sys.argv[1] if len(sys.argv) > 1 else "houston_B_R1.5_ev20170825_opulence"
    c = load_city(sys.argv[2] if len(sys.argv) > 2 else "houston")
    d = derived(c)
    rd = d / "runs" / run
    st = np.load(d / f"static{sys.argv[3] if len(sys.argv) > 3 else ''}.npz")
    g = json.loads(str(st["grid"]))
    cells = np.load(rd / "cells.npz")
    hmax = np.load(rd / "max_depth.npz")["max_depth"].astype(float)
    bed, cls = cells["bed"].astype(float), cells["classes"]
    r_, c_ = np.divmod(cells["pixel"], g["nx"])
    cent = np.column_stack([g["x0"] + (c_ + 0.5) * g["cell"], g["y1"] - (r_ + 0.5) * g["cell"]])
    tree = cKDTree(cent)

    lo0, la0, lo1, la1 = c["bbox_ll"]
    rows = [h for h in json.load(open(inputs(c, "validation") / "usgs_stn_harvey/hwms_all.json"))
            if h["event"] == 180 and lo0 <= h["longitude_dd"] <= lo1 and la0 <= h["latitude_dd"] <= la1]
    out = {"run": run, "screened": not UNSCREENED, "n_event_hwms_in_box": len(rows)}
    rows = [h for h in rows if h["hwm_quality"] in (1, 2, 3) and h.get("elev_ft") not in (None, "") and h.get("vdatum") == 2]
    out["n_quality1to3_navd88_with_elev"] = len(rows)
    t = to_utm(c)
    xy = np.array([t.transform(h["longitude_dd"], h["latitude_dd"]) for h in rows])
    inside = tree.query(xy)[0] <= R_DOMAIN
    rows, xy = [h for h, k in zip(rows, inside) if k], xy[inside]
    out["n_inside_domain"] = len(rows)

    geo = Transformer.from_crs("EPSG:4326+5703", "EPSG:4326+3855", always_xy=True)
    obs = np.array([geo.transform(h["longitude_dd"], h["latitude_dd"], float(h["elev_ft"]) * 0.3048)[2] for h in rows])
    off = obs - np.array([float(h["elev_ft"]) * 0.3048 for h in rows])
    if not np.all(np.isfinite(off)) or np.all(off == 0.0):
        raise SystemExit("geoid grids not applied (set PROJ_NETWORK=ON)")
    out["navd88_to_egm2008_offset_m"] = {"min": float(off.min()), "max": float(off.max())}

    tape = np.array([bool(WS_READING.search(f"{h.get('notes') or ''} | {h.get('location_description') or ''}".lower()))
                     for h in rows])
    if UNSCREENED:  # S0: no screens at all (tape-downs kept); error_all_m is then the unscreened set
        tape[:] = False
    out["n_tape_down"] = int(tape.sum())
    t_xy, t_obs = xy[tape], obs[tape]
    rows, xy, obs = [h for h, k in zip(rows, tape) if not k], xy[~tape], obs[~tape]
    p_xy, p_obs = xy.copy(), obs.copy()          # all S1 records before the merge, for the S2 mark-vs-mark test

    # merge marks within 100 m, keeping the highest
    order = np.argsort(-obs)
    taken, keep = np.zeros(len(obs), bool), []
    mt = cKDTree(xy)
    for i in order:
        if taken[i]:
            continue
        keep.append(i)
        taken[mt.query_ball_point(xy[i], R_MERGE)] = True
    keep = np.array(sorted(keep))
    out["n_merged_100m"] = int(len(obs) - len(keep))
    rows, xy, obs = [rows[i] for i in keep], xy[keep], obs[keep]

    # S2: observation-only consistency
    bad = np.zeros(len(obs), bool)
    if len(t_obs):
        for k, idx in enumerate(cKDTree(t_xy).query_ball_point(xy, R_MERGE)):
            bad[k] |= any(obs[k] < t_obs[j] for j in idx)
    for k, idx in enumerate(cKDTree(p_xy).query_ball_point(xy, R_MERGE)):
        bad[k] |= any(p_obs[j] - obs[k] > 3.0 for j in idx)
    out["n_inconsistent"] = int(bad.sum())
    out["inconsistent_ids"] = [rows[k]["id"] for k in np.flatnonzero(bad)]
    # S3: distance to a nested boundary edge
    near_edge = np.zeros(len(obs), bool)
    if c.get("boundary", {}).get("type") == "nested":
        x0, y1 = g["x0"], g["y1"]
        x1, y0 = x0 + g["nx"] * g["cell"], y1 - g["ny"] * g["cell"]
        dist = {"west": xy[:, 0] - x0, "east": x1 - xy[:, 0], "south": xy[:, 1] - y0, "north": y1 - xy[:, 1]}
        for e in c["boundary"]["edges"]:
            near_edge |= dist[e] <= 1000.0

    cell = np.empty(len(xy), int)
    on_land = np.zeros(len(xy), bool)
    for k, idx in enumerate(tree.query_ball_point(xy, R_MARK)):
        land = [i for i in idx if cls[i] != 1]
        if land:
            dd = np.hypot(*(cent[land] - xy[k]).T)
            cell[k], on_land[k] = land[int(np.argmin(dd))], True
        else:
            cell[k] = tree.query(xy[k])[1]
    wse = bed[cell] + hmax[cell]
    wland = np.full(len(xy), np.nan)
    for k, idx in enumerate(tree.query_ball_point(xy, R_MARK)):
        w = [i for i in idx if cls[i] != 1 and hmax[i] >= WET_M]
        if w:
            wland[k] = float(np.max(bed[w] + hmax[w]))
    wet = hmax[cell] >= WET_M
    err = wse - obs
    implied = obs - bed[cell]
    env = np.array([h["environment"] for h in rows])
    out.update({"n": int(len(obs)), "share_land_cell": float(on_land.mean()), "share_wet_at_mark": float(wet.mean()),
                "error_all_m": stats(err), "error_wet_marks_m": stats(err[wet]),
                "error_S2_consistent_m": None if UNSCREENED else stats(err[~bad]),
                "error_S3_consistent_off_edge_m": None if UNSCREENED else stats(err[~bad & ~near_edge]),
                "n_near_nested_edge": int(near_edge.sum()),
                "error_wet_land_max_m": stats((wland - obs)[np.isfinite(wland)]),
                "error_riverine_m": stats(err[env == "Riverine"]), "error_coastal_m": stats(err[env == "Coastal"]),
                "obs_minus_bed_m": {"median": float(np.median(implied)), "share_below_bed": float((implied < 0).mean())},
                "rules": __doc__.split("Rules (written before scoring")[1].split("Writes")[0].strip()})
    sfx = "_S0" if UNSCREENED else ""
    (d / f"hwm_wse_{run}{sfx}.json").write_text(json.dumps(out, indent=1))
    with open(d / f"hwm_wse_{run}{sfx}.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["id", "environment", "quality", "lat", "lon", "obs_wse_egm08_m", "model_bed_m", "model_maxdepth_m",
                    "model_wse_m", "error_m", "land_cell", "x", "y", "screen"])
        for j, (h, o, k, e, ln) in enumerate(zip(rows, obs, cell, err, on_land)):
            w.writerow([h["id"], h["environment"], h["hwm_quality"], h["latitude_dd"], h["longitude_dd"], round(o, 3),
                        round(bed[k], 3), round(hmax[k], 3), round(bed[k] + hmax[k], 3), round(e, 3), bool(ln),
                        round(xy[j, 0], 1), round(xy[j, 1], 1), "S0" if UNSCREENED else ("S1" if bad[j] else ("S2" if near_edge[j] else "S3"))])
    print(json.dumps({k: v for k, v in out.items() if k != "rules"}, indent=1))


if __name__ == "__main__":
    main()
