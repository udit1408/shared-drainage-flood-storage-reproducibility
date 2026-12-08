"""Score the global-tier B event runs against real flood observations (28 Oct 2026).

    ~/.venvs/floodastra-plus/bin/python case/score_global.py <city> [run] [static-tag]   # needs rasterio (use hec-hydrology env if absent)

[run] [static-tag] (29 Oct 2026): score a named run (e.g. the nested houston_core 10 m R1.6.1 run) on its own static file;
output files then carry the run name. Without them the R1.5 B event run is scored as before.

Rules (as Gurugram / Ahmedabad scoring, written before any run was scored):
- Model value at a point: depth50 = event-maximum depth of the mesh cells whose centroid lies within 50 m of the point
  (largest value; nearest-cell value is not used). Hit = depth50 >= 0.15 m.
- Detection AUC = P(depth50 at observed-flooded points > depth50 at 2,000 random built-up points) + 0.5 P(tie)
  (seed 20261028, same baseline points for every city/event); 95 % percentile bootstrap (2,000 resamples).
- Houston USGS HWMs: STN event 180 (Harvey), inside the model domain (nearest cell <= 300 m), quality 1-3 (+-0.2 ft or better),
  height above ground > 0 ft (a depth observation); HWMs within 100 m merged keeping the deepest. Depth error = depth50 -
  height above ground (m); median, IQR, share within +-0.3 m. Sensitivity: all qualities.
- Satellite flood footprints (Copernicus GFM / Sentinel-1) were downloaded but are NOT scored (user decision 28 Oct: SAR misses
  urban flooding). Dubai, Jakarta and Dhaka: no geolocated point/depth observations found, so no scoring.
Writes derived/<city>/global_validation_<event>.json and a listing CSV.
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import REPO, derived, load_city, to_utm  # noqa: E402
from spot_check import auc, boot_ci, merge  # noqa: E402

SEED, N_BASE, N_BOOT, FLOOD_M = 20261028, 2000, 2000, 0.15
CASES = {"houston": {"event": "ev20170825", "hwm": True}, "houston_core": {"event": "ev20170825", "hwm": True}}


def run_dir(d, name):
    for host in ("_opulence", "_arc", "_mac", "_liberty", "_dgx", ""):
        if (d / "runs" / (name + host) / "summary.json").exists():
            return d / "runs" / (name + host)
    raise SystemExit(f"missing run {name}")


def wilson(k, n, z=1.96):
    if n == 0:
        return [float("nan")] * 2
    p, dd = k / n, 1 + z * z / n
    c, h = p + z * z / (2 * n), z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return [float((c - h) / dd), float((c + h) / dd)]


class Model:
    def __init__(self, c, name, run=None, static_tag=""):
        from scipy.spatial import cKDTree
        self.c, self.d = c, derived(c)
        self.rd = self.d / "runs" / run if run else run_dir(self.d, f"{c['name']}_B_R1.5_{name}")
        st = np.load(self.d / f"static{static_tag}.npz")
        self.g = json.loads(str(st["grid"]))
        self.cls, self.domain = st["cls"], st["domain"]
        cells = np.load(self.rd / "cells.npz")
        self.hmax = np.load(self.rd / "max_depth.npz")["max_depth"].astype(float)
        g = self.g
        pix = cells["pixel"]
        r_, c_ = np.divmod(pix, g["nx"])
        self.pix = pix
        self.cent = np.column_stack([g["x0"] + (c_ + 0.5) * g["cell"], g["y1"] - (r_ + 0.5) * g["cell"]])
        self.tree = cKDTree(self.cent)
        self.cell_class = cells["classes"]
        # per-pixel max depth on the model grid (NaN outside the mesh)
        self.dep = np.full(g["ny"] * g["nx"], np.nan)
        np.fmax.at(self.dep, pix, self.hmax)
        self.dep = self.dep.reshape(g["ny"], g["nx"])

    def depth50(self, xy):
        out = np.zeros(len(xy))
        for k, idx in enumerate(self.tree.query_ball_point(xy, 50.0)):
            if idx:
                out[k] = float(np.max(self.hmax[idx]))
        return out

    def depth50_land(self, xy):
        """As depth50 but ignoring channel / water cells (class 1): depth on the floodplain next to the mark."""
        out = np.zeros(len(xy))
        for k, idx in enumerate(self.tree.query_ball_point(xy, 50.0)):
            idx = [i for i in idx if self.cell_class[i] != 1]
            if idx:
                out[k] = float(np.max(self.hmax[idx]))
        return out

    def near(self, xy):
        return self.tree.query(xy)[0]

    def baseline_builtup(self, rng):
        g = self.g
        bu = np.flatnonzero((self.cls == 2).ravel() & self.domain.ravel() & np.isfinite(self.dep.ravel()))
        pick = rng.choice(bu, N_BASE, replace=False)
        r, cc = np.divmod(pick, g["nx"])
        return np.column_stack([g["x0"] + (cc + rng.random(N_BASE)) * g["cell"], g["y1"] - (r + rng.random(N_BASE)) * g["cell"]])


# ----------------------------------------------------------------------------------------------- HWMs
def score_hwm(c, m, base_xy, rng):
    t = to_utm(c)
    rows = [h for h in json.load(open(REPO / "inputs" / c.get("inputs_from", c["name"]) / "validation/usgs_stn_harvey/hwms_all.json"))
            if h["event"] == 180]
    lo0, la0, lo1, la1 = c["bbox_ll"]
    rows = [h for h in rows if lo0 <= h["longitude_dd"] <= lo1 and la0 <= h["latitude_dd"] <= la1]
    out = {"n_event_hwms_in_box": len(rows)}
    listing = []
    base = m.depth50(base_xy)
    for setname, qual in (("main_quality_1to3", (1, 2, 3)), ("sensitivity_all_quality", (1, 2, 3, 4, 5, 6))):
        sel = [h for h in rows if h["hwm_quality"] in qual and h["height_above_ground"] not in (None, "")
               and float(h["height_above_ground"]) > 0.0]
        xy = np.array([t.transform(h["longitude_dd"], h["latitude_dd"]) for h in sel]) if sel else np.zeros((0, 2))
        dep_m = np.array([float(h["height_above_ground"]) * 0.3048 for h in sel])
        o = {"n_with_height_above_ground_gt0": len(sel)}
        if sel:
            inside = m.near(xy) <= 300.0
            o["n_outside_domain_300m"] = int((~inside).sum())
            xy, dep_m = xy[inside], dep_m[inside]
            sel = [h for h, k in zip(sel, inside) if k]
            keep, roots = merge(xy, dep_m)
            o["n_merged_100m"] = int(len(xy) - len(keep))
            xy_k, dep_k = xy[keep], dep_m[keep]
            sel_k = [sel[i] for i in keep]
            v = m.depth50(xy_k)
            hits = v >= FLOOD_M
            err = v - dep_k
            o["random_builtup_share_depth50_ge_0.15"] = float((base >= FLOOD_M).mean())
            o.update({"n": int(len(v)), "hits": int(hits.sum()), "hit_rate": float(hits.mean()),
                      "hit_rate_ci95_wilson": wilson(int(hits.sum()), len(v)),
                      "detection_auc_vs_builtup": {"auc": auc(v, base), "ci95": boot_ci([v], [base], rng)},
                      "depth_error_m": {"median": float(np.median(err)), "iqr": [float(np.percentile(err, 25)), float(np.percentile(err, 75))],
                                        "share_within_0.3m": float((np.abs(err) <= 0.3).mean()),
                                        "mean_abs": float(np.abs(err).mean()), "median_obs_depth_m": float(np.median(dep_k)),
                                        "median_model_depth_m": float(np.median(v))},
                      "by_environment": {e: {"n": int(sum(1 for h in sel_k if h["environment"] == e)),
                                             "hit_rate": float(np.mean([hh for hh, h in zip(hits, sel_k) if h["environment"] == e]))
                                             if any(h["environment"] == e for h in sel_k) else None}
                                         for e in ("Riverine", "Coastal")}})
            vl = m.depth50_land(xy_k)
            el = vl - dep_k
            o["land_cells_only_depth50"] = {"hit_rate": float((vl >= FLOOD_M).mean()),
                                            "auc_vs_builtup": auc(vl, m.depth50_land(base_xy)),
                                            "depth_error_median_m": float(np.median(el)),
                                            "depth_error_iqr_m": [float(np.percentile(el, 25)), float(np.percentile(el, 75))],
                                            "share_within_0.3m": float((np.abs(el) <= 0.3).mean())}
            if setname == "main_quality_1to3":
                for h, vv, d_, ht in zip(sel_k, v, dep_k, hits):
                    listing.append({"id": h["id"], "environment": h["environment"], "quality": h["hwm_quality"],
                                    "lat": h["latitude_dd"], "lon": h["longitude_dd"], "obs_depth_m": round(d_, 3),
                                    "model_depth50_m": round(float(vv), 3), "hit": bool(ht)})
        out[setname] = o
    return out, listing


def main():
    city = sys.argv[1]
    c = load_city(city)
    cs = CASES[city]
    rng = np.random.default_rng(SEED)
    run, tag = (sys.argv[2] if len(sys.argv) > 2 else None), (sys.argv[3] if len(sys.argv) > 3 else "")
    m = Model(c, cs["event"], run, tag)
    suffix = f"_{run}" if run else ""
    base_xy = m.baseline_builtup(rng)
    res = {"city": city, "event": cs["event"], "run": m.rd.name, "seed": SEED, "flood_threshold_m": FLOOD_M,
           "run_summary": {k: json.loads((m.rd / "summary.json").read_text())[k] for k in ("hours", "completed", "cells")},
           "event_rain": json.loads((derived(c) / "events" / f"{cs['event']}.json").read_text())}
    res["event_rain"] = {k: v for k, v in res["event_rain"].items() if k not in ("block_start_s", "block_end_s", "mm_h")}
    res["ledger_mass_residual_rel_to_rain"] = json.loads((m.rd / "summary.json").read_text())["ledger_m3"]["mass_residual_rel_to_rain"]
    if cs.get("hwm"):
        res["hwm"], listing = score_hwm(c, m, base_xy, rng)
        with open(derived(c) / f"global_validation_{cs['event']}{suffix}_hwm.csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(listing[0]))
            w.writeheader()
            w.writerows(listing)
    (derived(c) / f"global_validation_{cs['event']}{suffix}.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
