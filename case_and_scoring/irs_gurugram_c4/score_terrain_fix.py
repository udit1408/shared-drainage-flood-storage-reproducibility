"""Exploratory (post-hoc, PREREGISTRATION.md amendment A2) ranking metrics for Gurugram runs, terrain fix 25 Oct 2026.

    python case/score_terrain_fix.py <label>=<run_folder> [<label>=<run_folder> ...]

For each run (max depth over the run):
  depth50(p)        = maximum max-depth over case cells whose centroid lies within 50 m of p (nearest cell if none).
  AUC vs built-up   = P(depth50(report) > depth50(random built-up point)) + 0.5 P(tie); random points = case
                      class-2 centroids + U(-10, 10) m jitter, N = 2000, seed 20261024 (same pool rule as A1).
  AUC vs road       = same with class-6 (road) centroids.
  road-to-road AUC  = reports with a class-6 centroid within 25 m only; score = maximum over class-6 cells within
                      50 m; compared with random class-6 points scored the same way.
  MCG-hotspot AUC   = the 152 MCG-listed waterlogging points (inputs/hotspots/, refinement_class
                      agreement_reference_point_5m), storm-independent, scored on the 133 mm / 12 h run as the
                      reference event; vs random built-up and vs random road.
  Resolution control: the production mesh was refined to ~5 m cells around the MCG points (they were mesh refinement
  targets: ~128 cells within 50 m vs ~40 at random points, ~18 at news points), so a maximum over cells is biased by
  cell count. Two resolution-neutral variants are reported for every metric:
    lattice50 = maximum of the depth of the nearest cell centroid at the points of a fixed 10 m lattice within 50 m
                (81 sample points per site, independent of the cell count);
    mean50    = cell-area-weighted mean max-depth over cells within 50 m.
    area-matched AUC = observation points vs random built-up or road cells whose own area lies within a factor 1.5 of
                the area of the cell nearest to each observation point (20 random cells per point, cells farther than
                300 m from every point of the set), scored with depth50 and lattice50.
  95 % CI           = percentile bootstrap over the observation points (2000 resamples).
Report set: G2025_0709 primary set exactly as case/validate_news.py (flags, 100 m merge, domain test). Sensitivity:
all geocoded rows of the three storms (any flag) scored on the same run (labelled: the run forcing is the July 2025
event, so this mixes storms). Also: wet fraction (>= 0.15 m) of the domain, built-up and road cells.
Writes derived/terrain_fix_scores.json (merged by label).
"""
from __future__ import annotations

import glob
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from pyproj import Transformer
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
OBS = ROOT / "observations"
RUNS = ROOT / "derived/floodastra_runs"
OUT = ROOT / "derived/terrain_fix_scores.json"
SEED, N_RAND, N_BOOT = 20261024, 2000, 2000
R_SCORE, R_ONROAD = 50.0, 25.0
RADIUS = {"address": 50.0, "landmark": 200.0, "road_segment": 200.0, "locality": 500.0}
EXCLUDE = ("LONG_ROAD", "TEMPLATE_SUSPECT", "SPELL_UNCERTAIN", "VAGUE", "OUTSIDE_CORE", "UNDERPASS")
T = Transformer.from_crs(4326, 32643, always_xy=True)


def primary_points(storm: str, tree) -> np.ndarray:
    rep = pd.read_csv(OBS / f"news_reports_{storm}_geocoded.csv")
    flagged = rep.notes.fillna("").str.contains("|".join(EXCLUDE))
    rep = rep[~flagged & rep.lat.notna()].copy()
    rep["x"], rep["y"] = T.transform(rep.lon.to_numpy(), rep.lat.to_numpy())
    rep["r"] = rep.geocode_precision.map(RADIUS).fillna(500.0)
    rep = rep.sort_values("r").reset_index(drop=True)
    keep = []
    for i, r in rep.iterrows():
        if all(math.hypot(r.x - rep.x[j], r.y - rep.y[j]) > 100.0 for j in keep):
            keep.append(i)
    rep = rep.loc[keep]
    xy = rep[["x", "y"]].to_numpy()
    return xy[tree.query(xy)[0] < 300.0]


def all_geocoded_points(tree) -> np.ndarray:
    reps = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(str(OBS / "news_reports_G*_geocoded.csv")))])
    reps = reps[reps.lat.notna()]
    xy = np.column_stack(T.transform(reps.lon.to_numpy(), reps.lat.to_numpy()))
    return xy[tree.query(xy)[0] < 300.0]


def hotspot_points(tree) -> np.ndarray:
    d = pd.read_csv(ROOT / "inputs/hotspots/full_city_155_plus_all_tile1_hotspots_20260504.csv")
    d = d[d.refinement_class == "agreement_reference_point_5m"].drop_duplicates(["x", "y"])
    xy = d[["x", "y"]].to_numpy(float)
    return xy[tree.query(xy)[0] < 300.0]


def auc(a: np.ndarray, b: np.ndarray) -> float:
    a, b = np.asarray(a), np.asarray(b)
    if a.size == 0 or b.size == 0:
        return float("nan")
    bs = np.sort(b)
    lo = np.searchsorted(bs, a, "left")
    hi = np.searchsorted(bs, a, "right")
    return float(np.mean((lo + 0.5 * (hi - lo)) / bs.size))


def auc_ci(a, b, rng) -> list:
    if len(a) < 2:
        return [float("nan"), float("nan")]
    v = [auc(rng.choice(a, len(a)), rng.choice(b, len(b))) for _ in range(N_BOOT)]
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]


def score_run(folder: str) -> dict:
    run = RUNS / folder
    depth = np.load(run / "max_depth.npz")["max_depth"].astype(np.float64)
    cls = np.load(run / "classes.npy")
    em = np.load(run / "element_map.npy")
    area = np.load(run / "cell_area.npy")
    cent = np.load(ROOT / "inputs/mesh/citywide_anuga_mesh_arrays.npz")["centroids_world"][np.flatnonzero(em >= 0)]
    tree = cKDTree(cent)
    road = cls == 6
    rtree = cKDTree(cent[road])
    rdepth = depth[road]

    def d50(xy):
        out = np.empty(len(xy))
        for i, p in enumerate(xy):
            idx = tree.query_ball_point(p, R_SCORE)
            out[i] = depth[idx].max() if idx else depth[tree.query(p)[1]]
        return out

    off = np.array([(i, j) for i in range(-50, 51, 10) for j in range(-50, 51, 10) if i * i + j * j <= 2500.0], float)

    def lat50(xy):
        if len(xy) == 0:
            return np.empty(0)
        q = (np.asarray(xy)[:, None, :] + off[None]).reshape(-1, 2)
        return depth[tree.query(q)[1]].reshape(len(xy), -1).max(axis=1)

    def mean50(xy):
        out = np.empty(len(xy))
        for i, p in enumerate(xy):
            idx = tree.query_ball_point(p, R_SCORE) or [tree.query(p)[1]]
            out[i] = np.average(depth[idx], weights=area[idx])
        return out

    def d50_road(xy):
        out = np.full(len(xy), np.nan)
        for i, p in enumerate(xy):
            if rtree.query(p)[0] <= R_ONROAD:
                out[i] = rdepth[rtree.query_ball_point(p, R_SCORE)].max()
        return out

    rng = np.random.default_rng(SEED)
    rand = {}
    for name, k in (("builtup", 2), ("road", 6)):
        pool = cent[cls == k]
        rand[name] = pool[rng.integers(0, len(pool), N_RAND)] + rng.uniform(-10, 10, (N_RAND, 2))
    s_b, s_r = d50(rand["builtup"]), d50(rand["road"])
    alt = {"lattice50": (lat50, lat50(rand["builtup"]), lat50(rand["road"])),
           "mean50": (mean50, mean50(rand["builtup"]), mean50(rand["road"]))}
    s_rr = d50_road(rand["road"])
    s_rr = s_rr[~np.isnan(s_rr)]
    sets = {"G2025_0709_primary": primary_points("G2025_0709", tree),
            "all_geocoded_3storms_sensitivity": all_geocoded_points(tree),
            "MCG_hotspots_152": hotspot_points(tree)}
    res = {"run": folder, "wet_fraction_ge_0.15m": {
        "domain_area": float(area[depth >= 0.15].sum() / area.sum()),
        "builtup_area": float(area[(depth >= 0.15) & (cls == 2)].sum() / area[cls == 2].sum()),
        "road_area": float(area[(depth >= 0.15) & road].sum() / area[road].sum())},
        "random_cells_within_50m_median": {"builtup": float(np.median([len(tree.query_ball_point(p, R_SCORE)) for p in rand["builtup"][:300]])),
                                           "road": float(np.median([len(tree.query_ball_point(p, R_SCORE)) for p in rand["road"][:300]]))},
        "random_median_depth50_m": {"builtup": float(np.median(s_b)), "road": float(np.median(s_r)),
                                     "road_to_road": float(np.median(s_rr))}, "sets": {}}
    brng = np.random.default_rng(SEED + 1)
    for name, xy in sets.items():
        s = d50(xy)
        sr = d50_road(xy)
        sr = sr[~np.isnan(sr)]
        res["sets"][name] = {
            "n": int(len(xy)), "median_depth50_m": float(np.median(s)) if len(s) else None,
            "hit_rate_50m_ge_0.15": float(np.mean(s >= 0.15)) if len(s) else None,
            "random_hit_rate_50m_builtup": float(np.mean(s_b >= 0.15)),
            "random_hit_rate_50m_road": float(np.mean(s_r >= 0.15)),
            "auc_vs_builtup": auc(s, s_b), "auc_vs_builtup_ci95": auc_ci(s, s_b, brng),
            "auc_vs_road": auc(s, s_r), "auc_vs_road_ci95": auc_ci(s, s_r, brng),
            "road_to_road_n": int(sr.size), "road_to_road_auc": auc(sr, s_rr),
            "road_to_road_auc_ci95": auc_ci(sr, s_rr, brng),
            "cells_within_50m_median": float(np.median([len(tree.query_ball_point(p, R_SCORE)) for p in xy])) if len(xy) else None}
        if len(xy):
            a_obs = area[tree.query(xy)[1]]
            cand = np.flatnonzero(np.isin(cls, [2, 6]))
            far = cKDTree(xy).query(cent[cand])[0] > 300.0
            cand = cand[far]
            mrng = np.random.default_rng(SEED + 2)
            pick = []
            for a0 in a_obs:
                ok = cand[(area[cand] >= a0 / 1.5) & (area[cand] <= a0 * 1.5)]
                if ok.size:
                    pick.append(mrng.choice(ok, 20))
            pick = np.concatenate(pick)
            mpts = cent[pick] + mrng.uniform(-2, 2, (pick.size, 2))
            res["sets"][name].update({
                "area_matched_n_random": int(pick.size),
                "area_matched_auc_depth50": auc(s, d50(mpts)), "area_matched_auc_lattice50": auc(lat50(xy), lat50(mpts))})
        for k, (f, rb, rr) in alt.items():
            v = f(xy)
            res["sets"][name].update({f"{k}_auc_vs_builtup": auc(v, rb), f"{k}_auc_vs_builtup_ci95": auc_ci(v, rb, brng),
                                      f"{k}_auc_vs_road": auc(v, rr), f"{k}_auc_vs_road_ci95": auc_ci(v, rr, brng)})
    return res


def main(args: list[str]) -> None:
    allres = json.loads(OUT.read_text()) if OUT.exists() else {}
    for a in args:
        label, folder = a.split("=", 1)
        allres[label] = score_run(folder)
        print(label, json.dumps({k: {kk: (round(vv, 3) if isinstance(vv, float) else vv)
                                     for kk, vv in v.items() if "ci95" not in kk}
                                 for k, v in allres[label]["sets"].items()}, indent=1))
        print(" wet fraction", allres[label]["wet_fraction_ge_0.15m"])
    OUT.write_text(json.dumps(allres, indent=1))


if __name__ == "__main__":
    main(sys.argv[1:])
