"""Score a Gurugram run against news-reported waterlogging, following observations/PREREGISTRATION.md (with A1).

    python case/validate_news.py <run_folder> <storm_id>
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from pyproj import Transformer

ROOT = Path(__file__).resolve().parents[1]
OBS = ROOT / "observations"
RADIUS = {"address": 50.0, "landmark": 200.0, "road_segment": 200.0, "locality": 500.0}
EXCLUDE = ("LONG_ROAD", "TEMPLATE_SUSPECT", "SPELL_UNCERTAIN", "VAGUE", "OUTSIDE_CORE", "UNDERPASS")
FLOOD_M, SEED, N_SETS = 0.15, 20261024, 1000


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n; d = 1 + z * z / n; c = p + z * z / (2 * n); h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return ((c - h) / d, (c + h) / d)


def main(run: str, storm: str) -> None:
    run = Path(run)
    depth = np.load(run / "max_depth.npz")["max_depth"].astype(np.float64)
    classes = np.load(run / "classes.npy")
    em = np.load(run / "element_map.npy")
    cent = np.load(ROOT / "inputs/mesh/citywide_anuga_mesh_arrays.npz")["centroids_world"][np.flatnonzero(em >= 0)]
    from scipy.spatial import cKDTree  # noqa: PLC0415
    tree = cKDTree(cent)

    rep = pd.read_csv(OBS / f"news_reports_{storm}_geocoded.csv")
    n_all = len(rep)
    flagged = rep.notes.fillna("").str.contains("|".join(EXCLUDE))
    rep = rep[~flagged & rep.lat.notna()].copy()
    x, y = Transformer.from_crs(4326, 32643, always_xy=True).transform(rep.lon.to_numpy(), rep.lat.to_numpy())
    rep["x"], rep["y"] = x, y
    rep["r"] = rep.geocode_precision.map(RADIUS).fillna(500.0)
    # merge duplicates within 100 m (keep higher precision = smaller radius)
    rep = rep.sort_values("r").reset_index(drop=True)
    keep = []
    for i, r in rep.iterrows():
        if all(math.hypot(r.x - rep.x[j], r.y - rep.y[j]) > 100.0 for j in keep):
            keep.append(i)
    rep = rep.loc[keep]
    inside = np.array([tree.query((a, b))[0] < 300.0 for a, b in zip(rep.x, rep.y)])   # within the model domain
    n_outside = int((~inside).sum()); rep = rep[inside]

    def hit(px, py, r):
        idx = tree.query_ball_point((px, py), r)
        return bool(idx) and depth[idx].max() >= FLOOD_M

    hits = np.array([hit(a, b, r) for a, b, r in zip(rep.x, rep.y, rep.r)])
    n, k = len(hits), int(hits.sum()); H = k / n if n else float("nan")

    rng = np.random.default_rng(SEED)
    radii = rep.r.to_numpy()
    def baseline(mask):
        pool = cent[mask]
        rates = np.empty(N_SETS)
        for s in range(N_SETS):
            pts = pool[rng.integers(0, len(pool), n)] + rng.uniform(-10, 10, (n, 2))
            rates[s] = np.mean([hit(p[0], p[1], r) for p, r in zip(pts, radii)])
        return rates
    B = baseline(classes == 2); Br = baseline(classes == 6)
    res = {"storm": storm, "run": run.name, "n_reports_file": n_all, "n_flagged_excluded": int(flagged.sum()),
           "n_used": n, "n_outside_domain": n_outside, "hits": k, "H": H, "H_ci95": wilson(k, n),
           "B_median": float(np.median(B)), "B_p95": float(np.percentile(B, 95)),
           "Broad_median": float(np.median(Br)), "Broad_p95": float(np.percentile(Br, 95)),
           "pass_1_H_gt_Bp95": bool(H > np.percentile(B, 95)), "pass_2_H_minus_Bmed_ge_0.15": bool(H - np.median(B) >= 0.15),
           "pass_3_H_gt_Broad_p95": bool(H > np.percentile(Br, 95))}
    res["pass_all"] = res["pass_1_H_gt_Bp95"] and res["pass_2_H_minus_Bmed_ge_0.15"] and res["pass_3_H_gt_Broad_p95"]
    out = ROOT / f"derived/validation_{storm}_{run.name}.json"
    out.write_text(json.dumps(res, indent=1)); print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
