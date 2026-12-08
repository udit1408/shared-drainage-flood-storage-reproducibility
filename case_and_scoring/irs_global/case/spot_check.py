"""Ahmedabad spot check, scored exactly as registered in notes/ahmedabad_validation_passrule.md (written before the
event runs; nothing here was changed after model values were seen).

    ~/.venvs/floodastra-plus/bin/python case/spot_check.py ahmedabad

Implementation of the registered rule:
- Events: report date (date_ist) in the event's report days (31 Jul-1 Aug, 14 Sep, 18 Sep 2026); one B run per event
  (derived/<city>/runs/<city>_B_R1.5_<event>[_host]).
- Rows: main = review_status valid, or pending with gps_accuracy_m <= 50; sensitivity = valid only (any accuracy).
  Reports of the same event within 100 m are merged (single-linkage clusters), the deepest depth kept, at the
  location of that deepest report. Wet = depth_cm > 0, dry = depth_cm = 0.
- Model value depth50 = the event maximum depth (max_depth.npz) of the mesh cells whose centroid lies within 50 m
  of the point (largest value; 0 outside the domain or if no cell is within 50 m). Points outside the domain are kept
  and listed (flagged), never dropped.
- Baselines (fixed seed 20261026): 2,000 random built-up points (uniform inside WorldCover built-up cells of the
  domain, i.e. class 2 cells) and 2,000 random road points (uniform by length along OSM roads inside the domain).
  The same locations are used in every event; pooled AUC compares the wet reports of all events with the baseline
  values of all events (2,000 x 3 per baseline).
- AUC = P(depth50_wet > depth50_baseline) + 0.5 P(tie) (Mann-Whitney). 95 % CI: percentile bootstrap, 2,000
  resamples, resampling reports (by event) and baseline points independently.
- Wet-vs-dry AUC the same way (wet reports vs dry reports). Severity: signed error depth50 - reported depth (m),
  median and IQR, wet reports.
- Pass: CI lower bound of the pooled detection AUC > 0.5 against both baselines (main rows).
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import REPO, derived, load_city, to_utm  # noqa: E402

EVENTS = {"ev20260731": ["2026-07-31", "2026-08-01"], "ev20260914": ["2026-09-14"], "ev20260918": ["2026-09-18"]}
SEED = 20261026
N_BASE = 2000
N_BOOT = 2000


def run_dir(d, name):
    for host in ("", "_liberty", "_dgx", "_arc", "_mac"):
        if (d / "runs" / (name + host) / "summary.json").exists():
            return d / "runs" / (name + host)
    raise SystemExit(f"missing run {name}")


def merge(pts, depth, r=100.0):
    """Single-linkage clusters within r; keep the deepest report of each cluster."""
    n = len(pts)
    parent = list(range(n))

    def f(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a
    for i in range(n):
        d = np.hypot(*(pts - pts[i]).T)
        for j in np.flatnonzero(d <= r):
            a, b = f(i), f(int(j))
            if a != b:
                parent[a] = b
    roots = np.array([f(i) for i in range(n)])
    keep = []
    for rt in np.unique(roots):
        m = np.flatnonzero(roots == rt)
        keep.append(m[np.argmax(depth[m])])
    return np.array(sorted(keep)), roots


def auc(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    if x.size == 0 or y.size == 0:
        return float("nan")
    allv = np.concatenate([x, y])
    order = np.argsort(allv, kind="mergesort")
    ranks = np.empty(allv.size)
    sv = allv[order]
    i = 0
    while i < sv.size:                       # average ranks for ties
        j = i
        while j + 1 < sv.size and sv[j + 1] == sv[i]:
            j += 1
        ranks[order[i:j + 1]] = 0.5 * (i + j) + 1
        i = j + 1
    rx = ranks[:x.size].sum()
    return float((rx - x.size * (x.size + 1) / 2) / (x.size * y.size))


def boot_ci(xs_by_event, ys_by_event, rng):
    """xs/ys: lists (per event) of arrays; resample within each event."""
    vals = []
    for _ in range(N_BOOT):
        x = np.concatenate([v[rng.integers(0, v.size, v.size)] for v in xs_by_event if v.size])
        y = np.concatenate([v[rng.integers(0, v.size, v.size)] for v in ys_by_event if v.size])
        vals.append(auc(x, y))
    return [float(np.nanpercentile(vals, 2.5)), float(np.nanpercentile(vals, 97.5))]


class Sampler:
    def __init__(self, cent, hmax_by_event):
        from scipy.spatial import cKDTree
        self.tree = cKDTree(cent)
        self.h = hmax_by_event

    def depth50(self, xy, ev):
        out = np.zeros(len(xy))
        for k, idx in enumerate(self.tree.query_ball_point(xy, 50.0)):
            if idx:
                out[k] = float(np.max(self.h[ev][idx]))
        return out

    def inside(self, xy):
        d, _ = self.tree.query(xy)
        return d <= 30.0


def baselines(c, d, cells, rng):
    import shapely
    st = np.load(d / "static.npz")
    g = json.loads(str(st["grid"]))
    bu = np.flatnonzero((st["cls"] == 2).ravel() & st["domain"].ravel())
    pick = rng.choice(bu, N_BASE, replace=False)
    r, cc = np.divmod(pick, g["nx"])
    xb = g["x0"] + (cc + rng.random(N_BASE)) * g["cell"]
    yb = g["y1"] - (r + rng.random(N_BASE)) * g["cell"]
    t = to_utm(c)
    lines = []
    for e in json.loads((REPO / "inputs" / c["name"] / "osm" / "osm_roads.json").read_text())["elements"]:
        if "geometry" in e and len(e["geometry"]) >= 2:
            x, y = t.transform([p["lon"] for p in e["geometry"]], [p["lat"] for p in e["geometry"]])
            lines.append(shapely.LineString(np.column_stack([x, y])))
    dom = st["domain"]
    lens = np.array([ln.length for ln in lines])
    pts = []
    while len(pts) < N_BASE:                 # by length; keep points inside the domain
        k = rng.choice(len(lines), p=lens / lens.sum())
        p = lines[k].interpolate(rng.random() * lens[k])
        rr, c_ = int((g["y1"] - p.y) // g["cell"]), int((p.x - g["x0"]) // g["cell"])
        if 0 <= rr < g["ny"] and 0 <= c_ < g["nx"] and dom[rr, c_]:
            pts.append((p.x, p.y))
    return np.column_stack([xb, yb]), np.array(pts)


def main():
    c = load_city(sys.argv[1])
    d = derived(c)
    rng = np.random.default_rng(SEED)
    rows = list(csv.DictReader(open(REPO / "observations" / c["name"] / "ahmedabad_crowdsource_ai_verified_2026.csv")))
    t = to_utm(c)
    hmax, cent = {}, None
    for ev in EVENTS:
        rd = run_dir(d, f"{c['name']}_B_R1.5_{ev}")
        hmax[ev] = np.load(rd / "max_depth.npz")["max_depth"].astype(float)
        if cent is None:
            cells = np.load(rd / "cells.npz")
            st = np.load(d / "static.npz")
            g = json.loads(str(st["grid"]))
            # mesh cell centroids: two triangles per pixel; centroid ~ pixel centre (+/- cell/6), exact enough at 50 m
            r_, c_ = np.divmod(cells["pixel"], g["nx"])
            cent = np.column_stack([g["x0"] + (c_ + 0.5) * g["cell"], g["y1"] - (r_ + 0.5) * g["cell"]])
    S = Sampler(cent, hmax)
    bxy, rxy = baselines(c, d, None, rng)
    base = {"built-up": {ev: S.depth50(bxy, ev) for ev in EVENTS}, "road": {ev: S.depth50(rxy, ev) for ev in EVENTS}}
    result = {"rule": "notes/ahmedabad_validation_passrule.md", "seed": SEED, "sets": {}}
    listing = []
    for setname, sel in (("main", lambda r: r["review_status"] == "valid" or
                          (r["review_status"] == "pending" and float(r["gps_accuracy_m"] or 1e9) <= 50.0)),
                         ("sensitivity_valid_only", lambda r: r["review_status"] == "valid")):
        wet_by, dry_by, sev = {}, {}, []
        n_rows = {}
        for ev, days in EVENTS.items():
            rr = [r for r in rows if r["date_ist"] in days and sel(r)]
            n_rows[ev] = len(rr)
            if not rr:
                wet_by[ev] = dry_by[ev] = np.zeros(0)
                continue
            xy = np.array([t.transform(float(r["longitude"]), float(r["latitude"])) for r in rr])
            dep = np.array([float(r["depth_cm"]) for r in rr])
            keep, roots = merge(xy, dep)
            v = S.depth50(xy[keep], ev)
            ins = S.inside(xy[keep])
            wet = dep[keep] > 0
            wet_by[ev], dry_by[ev] = v[wet], v[~wet]
            sev += list(v[wet] - dep[keep][wet] / 100.0)
            for k, i in enumerate(keep):
                listing.append({"set": setname, "event": ev, "report_id": rr[i]["report_id"],
                                "merged_reports": int((roots == roots[i]).sum()), "depth_cm": dep[i],
                                "wet": bool(wet[k]), "model_depth50_m": round(float(v[k]), 3),
                                "in_domain": bool(ins[k]), "review_status": rr[i]["review_status"],
                                "gps_accuracy_m": rr[i]["gps_accuracy_m"]})
        out = {"rows_selected": n_rows,
               "points_after_merge": {ev: {"wet": int(wet_by[ev].size), "dry": int(dry_by[ev].size)} for ev in EVENTS}}
        for bname, bv in base.items():
            x = np.concatenate([wet_by[ev] for ev in EVENTS])
            y = np.concatenate([bv[ev] for ev in EVENTS])
            out[f"detection_auc_vs_{bname}"] = {
                "auc": auc(x, y), "ci95": boot_ci([wet_by[ev] for ev in EVENTS], [bv[ev] for ev in EVENTS], rng),
                "by_event": {ev: auc(wet_by[ev], bv[ev]) for ev in EVENTS}}
        x = np.concatenate([wet_by[ev] for ev in EVENTS])
        y = np.concatenate([dry_by[ev] for ev in EVENTS])
        out["wet_vs_dry_auc"] = {"auc": auc(x, y), "ci95": boot_ci([wet_by[ev] for ev in EVENTS],
                                                                   [dry_by[ev] for ev in EVENTS], rng),
                                 "n_wet": int(x.size), "n_dry": int(y.size)}
        sev = np.array(sev)
        out["severity_signed_error_m"] = {"median": float(np.median(sev)) if sev.size else None,
                                          "iqr": [float(np.percentile(sev, 25)), float(np.percentile(sev, 75))] if sev.size else None,
                                          "n": int(sev.size)}
        out["wet_reports_model_dry_share"] = float((x < 0.05).mean()) if x.size else None
        out["baseline_wet_share_ge_0.05m"] = {b: float(np.mean(np.concatenate(list(bv.values())) >= 0.05)) for b, bv in base.items()}
        if setname == "main":
            lo = [out[f"detection_auc_vs_{b}"]["ci95"][0] for b in base]
            out["pass"] = bool(all(v > 0.5 for v in lo))
        result["sets"][setname] = out
    (d / "spot_check_result.json").write_text(json.dumps(result, indent=1))
    with open(d / "spot_check_reports.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(listing[0]))
        w.writeheader()
        w.writerows(listing)
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
