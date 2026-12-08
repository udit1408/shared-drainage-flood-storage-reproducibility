"""Score a B event run against geolocated news / official flood reports (Gurugram rule), 28 Oct 2026.

    ~/miniconda3/envs/hec-hydrology/bin/python case/score_reports.py <city> [<city> ...]

Input: inputs/<city>/validation/reports.csv (report_id,date,place_name,lat,lon,geocode_method,precision,depth_text,
source_url,source_title,notes); web-derived, treated as data. Event run: CASES in case/score_global.py.
Rule (irs_gurugram/case/score_validation.py, news set):
- radius by location precision: address 50 m, landmark 200 m, road_segment 200 m, locality 500 m; rows without coordinates
  are listed and not scored; reports whose nearest model cell is > 300 m away are outside the domain (listed, not scored);
  reports within 100 m of each other are merged keeping the smaller radius.
- depthR = largest event-maximum depth of the cells within the report's radius (the nearest cell if none); hit = depthR >= 0.15 m.
- Random reference: 1,000 sets of n random built-up points (uniform inside built-up cells, +-10 m jitter) given the reports'
  radii; hit rate of the sets and the share of sets with at least as many hits (one-sided p).
- AUC (precision-radius, as Gurugram A4): depthR of the reports vs depthR of 2,000 random built-up points evaluated with the same
  radius, per radius class; n-weighted mean of the class AUCs; 95 % CI by resampling reports and reference points within class
  (2,000 resamples). Seed 20261028.
"""

from __future__ import annotations

import csv
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import REPO, derived, load_city, to_utm  # noqa: E402
from score_global import CASES as _C, Model  # noqa: E402
from spot_check import auc  # noqa: E402

EVENT = {"houston": "ev20170825", "jakarta": "ev20200101", "dubai": "ev20240416", "dhaka": "ev20250529",
         "bangkok": "ev20260925"}
RADIUS = {"address": 50.0, "landmark": 200.0, "road_segment": 200.0, "locality": 500.0}
SEED, FLOOD, DOMAIN_M, N_SETS, N_BASE, N_BOOT = 20261028, 0.15, 300.0, 1000, 2000, 2000


def depth_r(m, xy, r, land=False):
    """Largest event-maximum depth within r; land=True ignores channel / water cells (class 1)."""
    r = np.broadcast_to(np.asarray(r, float), (len(xy),))
    out = np.empty(len(xy))
    for i, (p, ri) in enumerate(zip(xy, r)):
        idx = m.tree.query_ball_point(p, ri)
        if land:
            idx = [j for j in idx if m.cell_class[j] != 1]
        out[i] = m.hmax[idx].max() if idx else (0.0 if land else m.hmax[m.tree.query(p)[1]])
    return out


def wilson(k, n, z=1.96):
    if n == 0:
        return [float("nan")] * 2
    p, d = k / n, 1 + z * z / n
    c, h = p + z * z / (2 * n), z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return [(c - h) / d, (c + h) / d]


def one(city):
    c = load_city(city)
    rng = np.random.default_rng(SEED)
    m = Model(c, EVENT[city])
    t = to_utm(c)
    rows = list(csv.DictReader(open(REPO / "inputs" / city / "validation" / "reports.csv")))
    out = {"city": city, "event": EVENT[city], "run": m.rd.name, "n_rows": len(rows)}
    use, listing = [], []
    for r in rows:
        rec = {"report_id": r["report_id"], "place_name": r["place_name"], "precision": r["precision"], "status": ""}
        if not r["lat"] or not r["lon"] or r["precision"] not in RADIUS:
            rec["status"] = "no coordinates / precision"
        else:
            x, y = t.transform(float(r["lon"]), float(r["lat"]))
            if m.near(np.array([[x, y]]))[0] > DOMAIN_M:
                rec["status"] = "outside domain"
            else:
                use.append({**r, "x": x, "y": y, "rad": RADIUS[r["precision"]], "rec": rec})
                continue
        listing.append(rec)
    out["n_no_coordinates"] = sum(1 for x in listing if x["status"].startswith("no"))
    out["n_outside_domain"] = sum(1 for x in listing if x["status"] == "outside domain")
    use.sort(key=lambda r: r["rad"])                 # merge within 100 m keeping the smaller radius
    keep = []
    for r in use:
        if any(math.hypot(r["x"] - k["x"], r["y"] - k["y"]) <= 100.0 for k in keep):
            r["rec"]["status"] = "merged (100 m)"
            listing.append(r["rec"])
        else:
            keep.append(r)
    out["n_merged_100m"] = len(use) - len(keep)
    out["n"] = len(keep)
    if not keep:
        return out, listing
    xy = np.array([[r["x"], r["y"]] for r in keep])
    rad = np.array([r["rad"] for r in keep])
    bu = np.flatnonzero((m.cls == 2).ravel() & m.domain.ravel() & np.isfinite(m.dep.ravel()))
    g = m.g
    # the same random sets / reference points for both variants
    set_xy = []
    for k in range(N_SETS):
        pick = rng.choice(bu, len(keep), replace=False)
        rr, cc = np.divmod(pick, g["nx"])
        set_xy.append(np.column_stack([g["x0"] + (cc + 0.5) * g["cell"], g["y1"] - (rr + 0.5) * g["cell"]]) + rng.uniform(-10, 10, (len(keep), 2)))
    pick = rng.choice(bu, N_BASE, replace=False)
    rr, cc = np.divmod(pick, g["nx"])
    bxy = np.column_stack([g["x0"] + (cc + rng.random(N_BASE)) * g["cell"], g["y1"] - (rr + rng.random(N_BASE)) * g["cell"]])

    def evaluate(land):
        o = {}
        v = depth_r(m, xy, rad, land)
        hit = v >= FLOOD
        if not land:
            for r_, vv, h in zip(keep, v, hit):
                r_["rec"].update({"status": "scored", "radius_m": r_["rad"], "model_depthR_m": round(float(vv), 3), "hit": bool(h),
                                  "depth_text": r_["depth_text"], "date": r_["date"]})
                listing.append(r_["rec"])
        else:
            for r_, vv in zip(keep, v):
                r_["rec"]["model_depthR_land_m"] = round(float(vv), 3)
        set_hits = np.array([(depth_r(m, p, rad, land) >= FLOOD).mean() for p in set_xy])
        o["hits"] = int(hit.sum())
        o["hit_rate"] = float(hit.mean())
        o["hit_rate_ci95_wilson"] = wilson(int(hit.sum()), len(keep))
        o["random_builtup_hit_rate_mean"] = float(set_hits.mean())
        o["random_builtup_hit_rate_p95"] = float(np.percentile(set_hits, 95))
        o["p_random_ge_observed"] = float((set_hits >= hit.mean() - 1e-12).mean())
        o["by_precision"] = {pn: {"n": int((rad == rv).sum()), "hits": int(hit[rad == rv].sum())} for pn, rv in
                             (("address (50 m)", 50.0), ("landmark/road_segment (200 m)", 200.0), ("locality (500 m)", 500.0))}
        base = {rv: depth_r(m, bxy, rv, land) for rv in sorted(set(rad))}
        classes = {rv: (v[rad == rv], base[rv]) for rv in base}

        def wauc(cl):
            tot = sum(len(a_) for a_, _ in cl.values())
            return sum(auc(a_, b_) * len(a_) for a_, b_ in cl.values() if len(a_)) / tot
        vals = []
        for _ in range(N_BOOT):
            cl = {rv: (a_[rng.integers(0, len(a_), len(a_))] if len(a_) else a_, b_[rng.integers(0, len(b_), len(b_))]) for rv, (a_, b_) in classes.items()}
            vals.append(wauc(cl))
        o["auc_radius_matched_vs_builtup"] = {"auc": float(wauc(classes)), "ci95": [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]}
        o["reference_builtup_share_depthR_ge_0.15_by_radius"] = {f"{int(rv)} m": float((b_ >= FLOOD).mean()) for rv, b_ in base.items()}
        o["median_model_depthR_m"] = float(np.median(v))
        return o
    out.update(evaluate(False))
    out["channel_cells_ignored"] = evaluate(True)
    out["ledger_mass_residual_rel_to_rain"] = json.loads((m.rd / "summary.json").read_text())["ledger_m3"]["mass_residual_rel_to_rain"]
    ev = json.loads((derived(c) / "events" / f"{EVENT[city]}.json").read_text())
    out["event_rain"] = {k: ev[k] for k in ("imerg", "imerg_window_total_mm", "scaling", "depth_mm", "peak_mm_h", "run_hours")}
    return out, listing


def main():
    for city in sys.argv[1:]:
        res, listing = one(city)
        d = derived(load_city(city))
        (d / f"global_validation_reports_{EVENT[city]}.json").write_text(json.dumps(res, indent=1))
        keys = sorted({k for r in listing for k in r})
        with open(d / f"global_validation_reports_{EVENT[city]}.csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=keys)
            w.writeheader()
            w.writerows(listing)
        print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
