"""PREREGISTRATION A7 part 1: crowdsourced AI-verified depth reports against the burn v2b runs of 7-8 Jul and 24-25 Aug 2026.

    python case/score_crowdsource.py            # part 1 (decides the A7 label)
    python case/score_crowdsource.py --part2    # part 2 (28 Jul, 6 Aug, 7-8 Aug 2026), same rules; plus a pooled 1+2
                                                # figure labelled exploratory. Writes derived/validation_crowdsource_A7_part2.json
                                                # and derived/validation_crowdsource_A7_part2_reports.csv

Detection AUC (depth50 at wet reports vs the A4 random built-up / road points), wet-vs-dry AUC, severity (secondary).
Main set: review_status valid and GPS accuracy <= 50 m; sensitivity adds pending. Writes derived/validation_crowdsource_A7.json
and derived/validation_crowdsource_A7_reports.csv (every report with its model value).
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parent))
import score_validation as sv  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "derived/floodastra_runs"
OBS = ROOT / "observations/crowdsource/gurugram_crowdsource_ai_verified_2026.csv"
EVENTS = {"G2026_0707": (("2026-07-07", "2026-07-08"), "gurugram_B_R1.5_G2026_0707_G1-burnv2b"),
          "G2026_0824": (("2026-08-24", "2026-08-25"), "gurugram_B_R1.5_G2026_0824_G1-burnv2b")}
SENS_RUN = {"G2026_0824": "gurugram_B_R1.5_G2026_0824r_G1-burnv2b"}
# Part 2 events (A7 "Part 2"). 6-8 Aug is two events, split on the IMERG series (case/imerg_hyetograph.py): ~15 h with
# almost no rain between 6 Aug 15:00 and 7 Aug 05:00; 7-8 Aug has only a ~4 h gap and is one event.
EVENTS_P2 = {"G2026_0728": (("2026-07-28",), "gurugram_B_R1.5_G2026_0728_G1-burnv2b"),
             "G2026_0806": (("2026-08-06",), "gurugram_B_R1.5_G2026_0806_G1-burnv2b"),
             "G2026_0807": (("2026-08-07", "2026-08-08"), "gurugram_B_R1.5_G2026_0807_G1-burnv2b")}
R50, MERGE_M = 50.0, 100.0

# Engine release of the runs scored (default R1.5 = the numbers in the MCG table). `--release R1.6.1` re-points every run
# folder (gurugram_B_<release>_<event>_G1-burnv2b) and writes the outputs with a _<release> suffix (R1.5 files untouched).
RELEASE, SUFFIX = "R1.5", ""
if "--release" in sys.argv:
    RELEASE = sys.argv[sys.argv.index("--release") + 1]
    if RELEASE != "R1.5":
        SUFFIX = f"_{RELEASE}"
        for _d in (EVENTS, EVENTS_P2):
            for _k, (_dates, _f) in list(_d.items()):
                _d[_k] = (_dates, _f.replace("_R1.5_", f"_{RELEASE}_"))
        SENS_RUN = {k: v.replace("_R1.5_", f"_{RELEASE}_") for k, v in SENS_RUN.items()}


def load_run(folder: str):
    run = RUNS / folder
    em = np.load(run / "element_map.npy")
    cent = np.load(ROOT / "inputs/mesh/citywide_anuga_mesh_arrays.npz")["centroids_world"][np.flatnonzero(em >= 0)]
    return cent, np.load(run / "max_depth.npz")["max_depth"].astype(np.float64), np.load(run / "classes.npy")


def reports(event_dates, include_pending: bool) -> pd.DataFrame:
    r = pd.read_csv(OBS)
    ok = r.date_ist.isin(event_dates) & (r.gps_accuracy_m <= 50.0)
    ok &= r.review_status.isin(["valid", "pending"] if include_pending else ["valid"])
    r = r[ok].copy()
    r["x"], r["y"] = sv.T.transform(r.longitude.to_numpy(), r.latitude.to_numpy())
    r = r.sort_values("depth_cm", ascending=False).reset_index(drop=True)
    keep = []
    for i, row in r.iterrows():                                  # merge within 100 m, deeper kept
        if all(math.hypot(row.x - r.x[j], row.y - r.y[j]) > MERGE_M for j in keep):
            keep.append(i)
    return r.loc[keep].reset_index(drop=True)


def score(include_pending: bool, sens: bool = False, events: dict = EVENTS) -> dict:
    rng = np.random.default_rng(sv.SEED)
    brng = np.random.default_rng(sv.SEED + 1)
    wet_all, dry_all, rb_all, rr_all, rows = [], [], {}, {}, []
    for ev, (dates, folder) in events.items():
        folder = SENS_RUN.get(ev, folder) if sens else folder
        cent, depth, cls = load_run(folder)
        tree = cKDTree(cent)

        def d50(xy):
            return np.array([depth[tree.query_ball_point(p, R50) or [tree.query(p)[1]]].max() for p in xy])

        r = reports(dates, include_pending)
        r = r[tree.query(r[["x", "y"]].to_numpy())[0] < sv.DOMAIN_M].reset_index(drop=True)
        r["model_depth50_m"] = d50(r[["x", "y"]].to_numpy()) if len(r) else []
        r["event"], r["run"] = ev, folder
        rows.append(r)
        wet_all.append(r.model_depth50_m[r.depth_cm > 0].to_numpy())
        dry_all.append(r.model_depth50_m[r.depth_cm == 0].to_numpy())
        for name, k in (("builtup", 2), ("road", 6)):
            pool = cent[cls == k]
            pts = pool[rng.integers(0, len(pool), sv.N_RAND)] + rng.uniform(-10, 10, (sv.N_RAND, 2))
            rb_all.setdefault(name, []).append(d50(pts))
    wet, dry = np.concatenate(wet_all), np.concatenate(dry_all)
    out = {"n_wet": int(wet.size), "n_dry": int(dry.size)}
    for name, parts in rb_all.items():
        base = np.concatenate(parts)
        out[f"detection_auc_vs_{name}"] = sv.auc(wet, base)
        out[f"detection_auc_vs_{name}_ci95"] = sv.auc_ci(wet, base, brng)
    if dry.size >= 3:
        out["wet_vs_dry_auc"] = sv.auc(wet, dry)
        out["wet_vs_dry_auc_ci95"] = sv.auc_ci(wet, dry, brng)
    allr = pd.concat(rows, ignore_index=True)
    w = allr[allr.depth_cm > 0]
    err = w.model_depth50_m - w.depth_cm / 100.0
    out["severity_median_signed_error_m"] = float(np.median(err)) if len(w) else None
    out["severity_class_agreement_pm1"] = float(np.mean([abs(_cls(a) - _cls(b / 100.0)) <= 1
                                                         for a, b in zip(w.model_depth50_m, w.depth_cm)])) if len(w) else None
    out["passes_A7"] = bool(all(out[f"detection_auc_vs_{k}_ci95"][0] > 0.5 for k in ("builtup", "road")))
    return out, allr


def _cls(d: float) -> int:                                      # section 1 classes: Less <= 0.5 < Moderate <= 1.2 < Very
    return 0 if d <= 0.5 else (1 if d <= 1.2 else 2)


def main_part2() -> None:
    cols = ["report_id", "event", "run", "timestamp_ist", "depth_cm", "depth_reference", "gps_accuracy_m", "review_status",
            "latitude", "longitude", "model_depth50_m"]
    res = {"note": "A7 part 2: reported separately from part 1; part 1 alone decides the A7 label. The pooled figure is "
                   "exploratory and does not change the label."}
    res["part2_main_valid_gps50"], table = score(False, events=EVENTS_P2)
    res["part2_sens_with_pending"], _ = score(True, events=EVENTS_P2)
    for ev in EVENTS_P2:
        res[f"part2_{ev}_only"], _ = score(False, events={ev: EVENTS_P2[ev]})
    pooled, _ = score(False, events={**EVENTS, **EVENTS_P2})
    pooled.pop("passes_A7")
    res["EXPLORATORY_pooled_part1_part2_main"] = pooled
    for k, v in res.items():
        if k.startswith("part2_"):
            v["ci_lower_gt_0.5_both_baselines_part2"] = v.pop("passes_A7")     # same arithmetic as the A7 rule; not the label
    (ROOT / f"derived/validation_crowdsource_A7_part2{SUFFIX}.json").write_text(json.dumps(res, indent=1))
    table[cols].to_csv(ROOT / f"derived/validation_crowdsource_A7_part2_reports{SUFFIX}.csv", index=False)
    print(json.dumps(res, indent=1))
    print(table[["event", "timestamp_ist", "depth_cm", "depth_reference", "model_depth50_m"]].to_string(index=False))


def main() -> None:
    if "--part2" in sys.argv:
        return main_part2()
    res = {}
    res["main_valid_gps50"], table = score(False)
    res["sens_with_pending"], _ = score(True)
    if all((RUNS / f).exists() for f in SENS_RUN.values()):      # forcing-sensitivity run (0824r) is optional
        res["sens_0824_reportshaped"], _ = score(False, sens=True)
    (ROOT / f"derived/validation_crowdsource_A7{SUFFIX}.json").write_text(json.dumps(res, indent=1))
    table[["report_id", "event", "run", "timestamp_ist", "depth_cm", "depth_reference", "gps_accuracy_m", "review_status",
           "latitude", "longitude", "model_depth50_m"]].to_csv(ROOT / f"derived/validation_crowdsource_A7_reports{SUFFIX}.csv", index=False)
    print(json.dumps(res, indent=1))
    print(table[["event", "timestamp_ist", "depth_cm", "model_depth50_m"]].to_string(index=False))


if __name__ == "__main__":
    main()
