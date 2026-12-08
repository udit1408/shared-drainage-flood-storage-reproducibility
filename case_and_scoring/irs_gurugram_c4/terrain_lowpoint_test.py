"""Step 1 diagnostic: are reported waterlogging sites local low points in the v73 1 m DTM?

For each point: relative elevation = (minimum DTM within r_site of the point) - (median DTM within R of the point),
r_site = geocode tolerance (25 m), R = 100 / 200 m. Reported sites (all geocoded, 3 storms) vs random built-up and
road points (case classes). AUC = P(report lower than random); 0.5 = no difference, > 0.5 = reports sit lower.
"""
from __future__ import annotations

import glob
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from pyproj import Transformer
from rasterio.windows import from_bounds

ROOT = Path(__file__).resolve().parents[1]
DTM = ROOT / "inputs/terrain_v73/dtm_1m.tif"
SEED = 20261024


def rel_elev(src, x, y, r_site=25.0, R=200.0):
    w = from_bounds(x - R, y - R, x + R, y + R, src.transform)
    a = src.read(1, window=w, masked=True).astype(float)
    if a.count() == 0:
        return np.nan
    t = src.window_transform(w)
    rows, cols = np.indices(a.shape)
    xs, ys = t * (cols + 0.5, rows + 0.5)
    d = np.hypot(xs - x, ys - y)
    near = a[(d <= r_site) & ~a.mask]
    ring = a[(d <= R) & ~a.mask]
    return float(near.min() - np.median(ring)) if near.size and ring.size else np.nan


def main(dtm: Path = DTM, label: str = "v73") -> dict:
    """1 m test on `dtm` (default the v73 source; `--dtm derived/terrain/dtm_1m_burn_v1.tif` for the burned DTM).
    Adds (25 Oct 2026) the 152 MCG points and the UNDERPASS-flagged reports, and writes derived/terrain_lowpoint_<label>.json."""
    import json

    reps = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(str(ROOT / "observations/news_reports_G*_geocoded.csv")))])
    reps = reps[reps.lat.notna()]
    x, y = Transformer.from_crs(4326, 32643, always_xy=True).transform(reps.lon.values, reps.lat.values)
    upass = reps.notes.fillna("").str.contains("UNDERPASS").to_numpy()
    hs = pd.read_csv(ROOT / "inputs/hotspots/full_city_155_plus_all_tile1_hotspots_20260504.csv")
    hs = hs[hs.refinement_class == "agreement_reference_point_5m"][["x", "y"]].to_numpy(float)
    # 25 Oct 2026 (A4): pump stations (35 sites) and the v4 geocodes (all geocoded rows, UNDERPASS rows apart)
    ps = pd.read_csv(ROOT / "observations/pump_stations.csv")
    pxy = np.column_stack(Transformer.from_crs(4326, 32643, always_xy=True).transform(ps.longitude.values, ps.latitude.values))
    r4 = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(str(ROOT / "observations/news_reports_G*_geocoded_v4.csv")))])
    r4 = r4[r4.lat.notna() & ~r4.notes.fillna("").str.contains("UNDERPASS")]
    r4xy = np.column_stack(Transformer.from_crs(4326, 32643, always_xy=True).transform(r4.lon.values, r4.lat.values))
    run = sorted((ROOT / "derived/floodastra_runs").glob("gurugram_B_R1.4_133mm12h_G1"))[0]
    em, cls = np.load(run / "element_map.npy"), np.load(run / "classes.npy")
    cent = np.load(ROOT / "inputs/mesh/citywide_anuga_mesh_arrays.npz")["centroids_world"][np.flatnonzero(em >= 0)]
    rng = np.random.default_rng(SEED)
    with rasterio.open(dtm) as src:
        b = src.bounds
        inside = lambda px, py: b.left + 250 < px < b.right - 250 and b.bottom + 250 < py < b.top - 250
        out = {}
        for R in (100.0, 200.0):
            rv = np.array([rel_elev(src, a, c, R=R) if inside(a, c) else np.nan for a, c in zip(x, y)])
            res = {"reports": rv[~upass], "underpass_reports": rv[upass],
                   "mcg": np.array([rel_elev(src, a, c, R=R) if inside(a, c) else np.nan for a, c in hs]),
                   "pumps": np.array([rel_elev(src, a, c, R=R) if inside(a, c) else np.nan for a, c in pxy]),
                   "reports_v4": np.array([rel_elev(src, a, c, R=R) if inside(a, c) else np.nan for a, c in r4xy])}
            for name, k in (("built-up", 2), ("roads", 6)):
                P = cent[cls == k]; P = P[[inside(*p) for p in P]]
                pts = P[rng.integers(0, len(P), 400)]
                res[name] = np.array([rel_elev(src, p[0], p[1], R=R) for p in pts])
            out[R] = res
    summ = {}
    for R, res in out.items():
        line = f"[{label}] R={R:.0f} m"
        summ[f"R{R:.0f}"] = {"underpass_reports_m": [round(float(v), 2) for v in res["underpass_reports"]]}
        for obs in ("reports", "mcg", "pumps", "reports_v4"):
            r = res[obs][~np.isnan(res[obs])]
            line += f" | {obs} n={r.size} median {np.median(r):+.2f} m"
            summ[f"R{R:.0f}"][f"{obs}_n"] = int(r.size)
            summ[f"R{R:.0f}"][f"{obs}_median_m"] = float(np.median(r))
            for name in ("built-up", "roads"):
                q = res[name][~np.isnan(res[name])]
                auc = float(np.mean([(rv < q).mean() + 0.5 * (rv == q).mean() for rv in r]))
                line += f" AUC(lower) vs {name} {auc:.2f}"
                summ[f"R{R:.0f}"][f"{obs}_auc_lower_vs_{name}"] = auc
                summ[f"R{R:.0f}"][f"{name}_median_m"] = float(np.median(q))
        line += f" | underpass reports {summ[f'R{R:.0f}']['underpass_reports_m']}"
        print(line)
    (ROOT / f"derived/terrain_lowpoint_{label}.json").write_text(json.dumps(summ, indent=1))
    return summ


if __name__ == "__main__" and "--bed" not in __import__("sys").argv:
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--dtm", default=str(DTM))
    ap.add_argument("--label", default="v73")
    a = ap.parse_args()
    main(Path(a.dtm), a.label)


# ---------------------------------------------------------------- 25 Oct 2026: the same test on the case cell bed
def bed_test() -> dict:
    """Relative elevation on the case bed (cell values), before and after the terrain burn (cells re-aggregated
    from the burned 1 m DTM as in gurugram_case._burned_bed).

    rel = min(bed at a 5 m lattice within 25 m) - median(bed at a 10 m lattice within R), bed = value of the nearest
    active cell centroid (lattice sampling, so the result does not depend on the cell count). Variants: v73 cell bed
    (as G1), burn v1 (underpasses 5.5 m + open/box culverts), burn v1 + road-lower 0.3 m. Points: all geocoded reports (3 storms),
    the UNDERPASS-flagged reports, the 152 MCG points; random built-up / road cells (400 each, seed 20261024).
    """
    import json
    import sys

    from scipy.spatial import cKDTree


    st = np.load(sorted(ROOT.glob("derived/static_4e751717e3.npz"))[0])
    act = st["active"]
    cent0 = np.load(ROOT / "inputs/mesh/citywide_anuga_mesh_arrays.npz")["centroids_world"]
    idx = np.flatnonzero(act)
    tree = cKDTree(cent0[idx])
    cls = st["cls"]
    reps = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(str(ROOT / "observations/news_reports_G*_geocoded.csv")))])
    reps = reps[reps.lat.notna()]
    rx, ry = Transformer.from_crs(4326, 32643, always_xy=True).transform(reps.lon.values, reps.lat.values)
    rep_xy = np.column_stack([rx, ry])
    upass = reps.notes.fillna("").str.contains("UNDERPASS").to_numpy()
    hs = pd.read_csv(ROOT / "inputs/hotspots/full_city_155_plus_all_tile1_hotspots_20260504.csv")
    hs = hs[hs.refinement_class == "agreement_reference_point_5m"][["x", "y"]].to_numpy(float)
    # 25 Oct 2026 (A4): pump stations (35 sites) and the v4 geocodes (all geocoded rows, UNDERPASS rows apart)
    ps = pd.read_csv(ROOT / "observations/pump_stations.csv")
    pxy = np.column_stack(Transformer.from_crs(4326, 32643, always_xy=True).transform(ps.longitude.values, ps.latitude.values))
    r4 = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(str(ROOT / "observations/news_reports_G*_geocoded_v4.csv")))])
    r4 = r4[r4.lat.notna() & ~r4.notes.fillna("").str.contains("UNDERPASS")]
    r4xy = np.column_stack(Transformer.from_crs(4326, 32643, always_xy=True).transform(r4.lon.values, r4.lat.values))
    rng = np.random.default_rng(SEED)
    rand = {n: cent0[idx][cls[idx] == k][rng.integers(0, (cls[idx] == k).sum(), 400)] for n, k in (("built-up", 2), ("roads", 6))}
    near = np.array([(i, j) for i in range(-25, 26, 5) for j in range(-25, 26, 5) if i * i + j * j <= 625], float)
    out = {}
    use_min = st["corridor"] | st["crossing"]
    for label, cf in {"v73_cell_bed": None, "burn_v1": "derived/terrain/cells_burn_v1.npz",
                      "burn_v1_roadlower0.3m": "derived/terrain/cells_burn_v1_roadlower0.3m.npz"}.items():
        if cf is None:
            bed = st["bed"]
        else:
            c = np.load(ROOT / cf)
            bv = np.where(use_min & np.isfinite(c["dtm_min_m"]), c["dtm_min_m"], c["dtm_mean_m"])
            bed = np.where((c["n_pix"] > 0) & np.isfinite(bv), bv, st["bed"])
        b = bed[idx]
        res = {}
        for R in (100.0, 200.0):
            ring = np.array([(i, j) for i in np.arange(-R, R + 1, 10) for j in np.arange(-R, R + 1, 10) if i * i + j * j <= R * R])

            def rel(xy):
                xy = np.asarray(xy, float)
                if xy.size == 0:
                    return np.empty(0)
                lo = b[tree.query((xy[:, None] + near).reshape(-1, 2))[1]].reshape(len(xy), -1).min(1)
                md = np.median(b[tree.query((xy[:, None] + ring).reshape(-1, 2))[1]].reshape(len(xy), -1), axis=1)
                return lo - md
            r_all, r_up, r_hs = rel(rep_xy[~upass]), rel(rep_xy[upass]), rel(hs)
            q = {n: rel(p) for n, p in rand.items()}
            auc = lambda a, c: float(np.mean([(v < c).mean() + 0.5 * (v == c).mean() for v in a])) if len(a) else float("nan")
            res[f"R{R:.0f}"] = {"reports_n": int(r_all.size), "reports_median_m": float(np.median(r_all)),
                                "underpass_reports_m": [round(float(v), 2) for v in r_up],
                                "mcg_median_m": float(np.median(r_hs)),
                                **{f"{n}_median_m": float(np.median(v)) for n, v in q.items()},
                                **{f"auc_reports_lower_vs_{n}": auc(r_all, v) for n, v in q.items()},
                                **{f"auc_mcg_lower_vs_{n}": auc(r_hs, v) for n, v in q.items()}}
        out[label] = res
        print(label, json.dumps(res, indent=1))
    (ROOT / "derived/terrain_lowpoint_bed_test.json").write_text(json.dumps(out, indent=1))
    return out


if __name__ == "__main__" and len(__import__("sys").argv) > 1 and __import__("sys").argv[1] == "--bed":
    bed_test()
