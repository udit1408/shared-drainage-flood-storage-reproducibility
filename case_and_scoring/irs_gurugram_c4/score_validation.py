"""Per-storm and pooled validation of Gurugram runs (PREREGISTRATION.md sections 2-5 with A1, exploratory A2/A4).

    python case/score_validation.py --tag _G1-burnv2 [--release R1.5] [--label burnv2]

Runs (B): gurugram_B_<release>_133mm12h<tag> (G2025_0709 reports; reference run for MCG and pumps),
          gurugram_B_<release>_G2026_0707<tag>, gurugram_B_<release>_G2026_0824<tag> (primary for G2026_0824),
          gurugram_B_<release>_G2026_0824r<tag> (forcing sensitivity, never pooled).
Sets per run:
  news primary set (section 2 flags, 100 m merge keeping the smaller radius and the deeper class, domain test
  = nearest cell < 300 m), v4 geocodes (main, A3c/A4 revision), v3 and v1 (fixed-rule) for comparison;
  MCG 152 points; pump stations (35 sites; sensitivities: 100 m merge, + 4 NHAI PD Dwarka sites).
Metrics:
  pre-registered hit test (r by precision, >= 0.15 m, 1000 random sets built-up / road, seed 20261024; identical to
  case/validate_news.py per storm) per storm and pooled (per set index: summed hits / pooled n);
  exploratory AUCs as case/score_terrain_fix.py (depth50, lattice50, mean50, area-matched, road-to-road) plus the
  A4 precision-radius AUC; pooled news AUC = n-weighted mean of within-storm AUCs, CI by resampling within storms;
  severity agreement (section 5) for rows with depth_class, vs random built-up points with the same radii.
Writes derived/validation_scores_<label>.json.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from pyproj import Transformer
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
OBS = ROOT / "observations"
RUNS = ROOT / "derived/floodastra_runs"
SEED, N_RAND, N_BOOT, N_SETS = 20261024, 2000, 2000, 1000
FLOOD_M, R_SCORE, R_ONROAD, DOMAIN_M = 0.15, 50.0, 25.0, 300.0
RADIUS = {"address": 50.0, "landmark": 200.0, "road_segment": 200.0, "locality": 500.0}
EXCLUDE = ("LONG_ROAD", "TEMPLATE_SUSPECT", "SPELL_UNCERTAIN", "VAGUE", "OUTSIDE_CORE", "UNDERPASS")
CLASS_ORDER = {"Less": 0, "Moderate": 1, "Very": 2}
T = Transformer.from_crs(4326, 32643, always_xy=True)
STORMS = {"G2025_0709": "133mm12h", "G2026_0707": "G2026_0707", "G2026_0824": "G2026_0824"}
SENS_RUNS = {"G2026_0824": "G2026_0824r"}


def model_class(d: float) -> str:
    return "Less" if d <= 0.5 else ("Moderate" if d <= 1.2 else "Very")


def wilson(k: int, n: int, z: float = 1.96) -> list:
    if n == 0:
        return [float("nan")] * 2
    p = k / n; d = 1 + z * z / n; c = p + z * z / (2 * n); h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return [(c - h) / d, (c + h) / d]


def auc(a, b) -> float:
    a, b = np.asarray(a, float), np.asarray(b, float)
    if a.size == 0 or b.size == 0:
        return float("nan")
    bs = np.sort(b)
    lo, hi = np.searchsorted(bs, a, "left"), np.searchsorted(bs, a, "right")
    return float(np.mean((lo + 0.5 * (hi - lo)) / bs.size))


def auc_ci(a, b, rng) -> list:
    if len(a) < 2:
        return [float("nan")] * 2
    v = [auc(rng.choice(a, len(a)), rng.choice(b, len(b))) for _ in range(N_BOOT)]
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]


# ------------------------------------------------------------------ observation sets
def tolerant_lookup():
    t = pd.read_csv(OBS / "depth_word_table.csv")
    rows = []
    for _, r in t.iterrows():
        if pd.isna(r.depth_class):
            continue
        for alt in str(r.depth_word).lower().replace("(nearly) ", "").split(" / "):
            rows.append((alt.strip(), set(str(r.tolerant_classes).split("|"))))
    rows.sort(key=lambda x: -len(x[0]))
    return rows


def tolerant_for(text: str, cls: str, table) -> tuple[set, str]:
    s = str(text).lower()
    for alt, tol in table:
        if alt and alt in s:
            return tol, alt
    return {cls}, "(exact only: no table word matched)"


def news_set(storm: str, geo: str, tree) -> tuple[pd.DataFrame, dict]:
    f = OBS / (f"news_reports_{storm}_geocoded.csv" if geo == "v1" else f"news_reports_{storm}_geocoded_{geo}.csv")
    rep = pd.read_csv(f)
    n = {"file": str(f.relative_to(ROOT)), "n_file": len(rep), "n_with_coords": int(rep.lat.notna().sum())}
    flagged = rep.notes.fillna("").str.contains("|".join(EXCLUDE))
    n["n_flagged_excluded"] = int(flagged.sum())
    n["n_flagged_with_coords"] = int((flagged & rep.lat.notna()).sum())
    n["n_no_coords_unflagged"] = int((~flagged & rep.lat.isna()).sum())
    rep = rep[~flagged & rep.lat.notna()].copy()
    rep["x"], rep["y"] = T.transform(rep.lon.to_numpy(), rep.lat.to_numpy())
    rep["r"] = rep.geocode_precision.map(RADIUS).fillna(500.0)
    rep = rep.sort_values("r", kind="stable").reset_index(drop=True)
    keep, owner = [], {}
    for i, r in rep.iterrows():
        near = [j for j in keep if math.hypot(r.x - rep.x[j], r.y - rep.y[j]) <= 100.0]
        if near:
            owner[i] = near[0]
        else:
            keep.append(i)
    rep["cls_merged"] = rep.depth_class
    for i, j in owner.items():                      # deeper class wins (section 6)
        ci, cj = rep.depth_class[i], rep.cls_merged[j]
        if isinstance(ci, str) and (not isinstance(cj, str) or CLASS_ORDER[ci] > CLASS_ORDER[cj]):
            rep.loc[j, "cls_merged"] = ci
            rep.loc[j, "depth_text"] = rep.depth_text[i]
    n["n_merged_100m"] = len(owner)
    rep = rep.loc[keep]
    inside = tree.query(rep[["x", "y"]].to_numpy())[0] < DOMAIN_M
    n["n_outside_domain"] = int((~inside).sum())
    rep = rep[inside].reset_index(drop=True)
    n["n_used"] = len(rep)
    return rep, n


def mcg_set(tree):
    d = pd.read_csv(ROOT / "inputs/hotspots/full_city_155_plus_all_tile1_hotspots_20260504.csv")
    d = d[d.refinement_class == "agreement_reference_point_5m"]
    n = {"n_file_rows_mcg": len(d)}
    d = d.drop_duplicates(["x", "y"])
    xy = d[["x", "y"]].to_numpy(float)
    ok = tree.query(xy)[0] < DOMAIN_M
    n.update(n_unique=len(d), n_outside_domain=int((~ok).sum()), n_used=int(ok.sum()))
    return xy[ok], n


def pump_set(tree, variant: str):
    s = pd.read_csv(OBS / "pump_stations.csv")
    n = {"n_records": int(s.n_pumps.sum()), "n_sites_identical_coords": len(s)}
    if variant == "plus_nhai_dwarka":
        o = pd.read_csv(OBS / "pump_stations_nhai_dwarka_sensitivity.csv")
        s = pd.concat([s, o], ignore_index=True)
        n["n_sites_added_nhai_dwarka"] = len(o)
    s["x"], s["y"] = T.transform(s.longitude.to_numpy(), s.latitude.to_numpy())
    if variant == "merge100m":
        keep = []
        for i, r in s.iterrows():
            if all(math.hypot(r.x - s.x[j], r.y - s.y[j]) > 100.0 for j in keep):
                keep.append(i)
        n["n_merged_100m"] = len(s) - len(keep)
        s = s.loc[keep]
    xy = s[["x", "y"]].to_numpy()
    ok = tree.query(xy)[0] < DOMAIN_M
    n.update(n_outside_domain=int((~ok).sum()), outside=list(s.site_id[~ok]), n_used=int(ok.sum()))
    return xy[ok], n


# ------------------------------------------------------------------ run scorer
class Run:
    def __init__(self, folder: str):
        run = RUNS / folder
        self.folder = folder
        self.depth = np.load(run / "max_depth.npz")["max_depth"].astype(np.float64)
        self.cls = np.load(run / "classes.npy")
        em = np.load(run / "element_map.npy")
        self.area = np.load(run / "cell_area.npy")
        self.cent = np.load(ROOT / "inputs/mesh/citywide_anuga_mesh_arrays.npz")["centroids_world"][np.flatnonzero(em >= 0)]
        self.tree = cKDTree(self.cent)
        road = self.cls == 6
        self.rtree, self.rdepth = cKDTree(self.cent[road]), self.depth[road]
        self.off = np.array([(i, j) for i in range(-50, 51, 10) for j in range(-50, 51, 10) if i * i + j * j <= 2500.0], float)
        rng = np.random.default_rng(SEED)
        self.rand = {}
        for name, k in (("builtup", 2), ("road", 6)):
            pool = self.cent[self.cls == k]
            self.rand[name] = pool[rng.integers(0, len(pool), N_RAND)] + rng.uniform(-10, 10, (N_RAND, 2))
        self.rs = {k: {"depth50": self.dR(v, R_SCORE), "lattice50": self.lat50(v), "mean50": self.mean50(v)}
                   for k, v in self.rand.items()}
        rr = self.d50_road(self.rand["road"])
        self.rs_rr = rr[~np.isnan(rr)]
        self._rad_cache = {}

    def dR(self, xy, r):
        r = np.broadcast_to(np.asarray(r, float), (len(xy),))
        out = np.empty(len(xy))
        for i, (p, ri) in enumerate(zip(xy, r)):
            idx = self.tree.query_ball_point(p, ri)
            out[i] = self.depth[idx].max() if idx else self.depth[self.tree.query(p)[1]]
        return out

    def lat50(self, xy):
        if len(xy) == 0:
            return np.empty(0)
        q = (np.asarray(xy)[:, None, :] + self.off[None]).reshape(-1, 2)
        return self.depth[self.tree.query(q)[1]].reshape(len(xy), -1).max(axis=1)

    def mean50(self, xy):
        out = np.empty(len(xy))
        for i, p in enumerate(xy):
            idx = self.tree.query_ball_point(p, R_SCORE) or [self.tree.query(p)[1]]
            out[i] = np.average(self.depth[idx], weights=self.area[idx])
        return out

    def d50_road(self, xy):
        out = np.full(len(xy), np.nan)
        for i, p in enumerate(xy):
            if self.rtree.query(p)[0] <= R_ONROAD:
                out[i] = self.rdepth[self.rtree.query_ball_point(p, R_SCORE)].max()
        return out

    def rand_radius(self, kind: str, r: float):
        key = (kind, r)
        if key not in self._rad_cache:
            self._rad_cache[key] = self.dR(self.rand[kind], r)
        return self._rad_cache[key]

    def hit(self, p, r) -> bool:
        idx = self.tree.query_ball_point(p, r)
        return bool(idx) and self.depth[idx].max() >= FLOOD_M

    # ---- pre-registered test (same RNG sequence as case/validate_news.py)
    def prereg(self, rep: pd.DataFrame) -> dict:
        xy, radii = rep[["x", "y"]].to_numpy(), rep.r.to_numpy()
        hits = np.array([self.hit(p, r) for p, r in zip(xy, radii)])
        n, k = len(hits), int(hits.sum())
        rng = np.random.default_rng(SEED)
        out = {"n": n, "hits": k}
        for name, cl in (("B", 2), ("Broad", 6)):
            pool = self.cent[self.cls == cl]
            hk = np.empty(N_SETS, int)
            for s in range(N_SETS):
                pts = pool[rng.integers(0, len(pool), n)] + rng.uniform(-10, 10, (n, 2))
                hk[s] = sum(self.hit(p, r) for p, r in zip(pts, radii))
            out[f"{name}_hits_per_set"] = hk
        return out

    # ---- exploratory metrics for one point set
    def explore(self, xy, radii=None, rng=None) -> dict:
        rng = rng or np.random.default_rng(SEED + 1)
        res = {"n": int(len(xy))}
        if len(xy) == 0:
            return res
        s = self.dR(xy, R_SCORE)
        res.update({"median_depth50_m": float(np.median(s)), "scores_depth50": s.tolist(),
                    "hit_rate_50m_ge_0.15": float(np.mean(s >= FLOOD_M)),
                    "cells_within_50m_median": float(np.median([len(self.tree.query_ball_point(p, R_SCORE)) for p in xy]))})
        for k in ("builtup", "road"):
            res[f"auc_depth50_vs_{k}"] = auc(s, self.rs[k]["depth50"])
            res[f"auc_depth50_vs_{k}_ci95"] = auc_ci(s, self.rs[k]["depth50"], rng)
        for var, f in (("lattice50", self.lat50), ("mean50", self.mean50)):
            v = f(xy)
            res[f"scores_{var}"] = v.tolist()
            for k in ("builtup", "road"):
                res[f"auc_{var}_vs_{k}"] = auc(v, self.rs[k][var])
                res[f"auc_{var}_vs_{k}_ci95"] = auc_ci(v, self.rs[k][var], rng)
        sr = self.d50_road(xy)
        sr = sr[~np.isnan(sr)]
        res.update({"road_to_road_n": int(sr.size), "auc_road_to_road": auc(sr, self.rs_rr),
                    "auc_road_to_road_ci95": auc_ci(sr, self.rs_rr, rng)})
        a_obs = self.area[self.tree.query(xy)[1]]
        cand = np.flatnonzero(np.isin(self.cls, [2, 6]))
        cand = cand[cKDTree(xy).query(self.cent[cand])[0] > 300.0]
        mrng = np.random.default_rng(SEED + 2)
        pick = [mrng.choice(ok, 20) for a0 in a_obs
                if (ok := cand[(self.area[cand] >= a0 / 1.5) & (self.area[cand] <= a0 * 1.5)]).size]
        if pick:
            pick = np.concatenate(pick)
            mpts = self.cent[pick] + mrng.uniform(-2, 2, (pick.size, 2))
            res.update({"area_matched_n_random": int(pick.size), "auc_area_matched_depth50": auc(s, self.dR(mpts, R_SCORE)),
                        "auc_area_matched_lattice50": auc(self.lat50(xy), self.lat50(mpts))})
        if radii is not None:                                   # A4 precision-radius AUC
            sp = self.dR(xy, radii)
            res["scores_precision_radius"] = sp.tolist()
            prng = np.random.default_rng(SEED + 3)
            for k in ("builtup", "road"):
                draw = prng.choice(radii, N_RAND)
                rv = np.empty(N_RAND)
                for rr in np.unique(draw):
                    m = draw == rr
                    rv[m] = self.rand_radius(k, float(rr))[m]
                res[f"scores_rand_precision_radius_{k}"] = rv.tolist()
                res[f"auc_precision_radius_vs_{k}"] = auc(sp, rv)
                res[f"auc_precision_radius_vs_{k}_ci95"] = auc_ci(sp, rv, rng)
        return res

    def severity(self, rep: pd.DataFrame, table) -> dict:
        r = rep[rep.cls_merged.notna()]
        rows, ex, tol, rex, rtol = [], 0, 0, [], []
        conf = {}
        rng = np.random.default_rng(SEED + 4)
        pool = self.cent[self.cls == 2]
        for _, q in r.iterrows():
            d = self.dR(np.array([[q.x, q.y]]), q.r)[0]
            mc = model_class(d)
            tset, word = tolerant_for(q.depth_text, q.cls_merged, table)
            e, t = mc == q.cls_merged, mc in tset
            ex += e; tol += t
            conf[f"{q.cls_merged}->{mc}"] = conf.get(f"{q.cls_merged}->{mc}", 0) + 1
            pts = pool[rng.integers(0, len(pool), 200)] + rng.uniform(-10, 10, (200, 2))
            rc = [model_class(v) for v in self.dR(pts, q.r)]
            rex.append(np.mean([c == q.cls_merged for c in rc])); rtol.append(np.mean([c in tset for c in rc]))
            rows.append({"location": q.location_text, "depth_text": q.depth_text, "report_class": q.cls_merged,
                         "radius_m": q.r, "model_max_within_r_m": float(d), "model_class": mc,
                         "tolerant_classes": sorted(tset), "tolerant_word": word, "exact": bool(e), "tolerant": bool(t)})
        n = len(rows)
        return {"n": n, "exact": ex, "tolerant": tol, "random_builtup_exact_mean": float(np.mean(rex)) if n else None,
                "random_builtup_tolerant_mean": float(np.mean(rtol)) if n else None, "confusion": conf, "rows": rows}


def prereg_summary(parts: list[dict]) -> dict:
    n = sum(p["n"] for p in parts); k = sum(p["hits"] for p in parts)
    H = k / n if n else float("nan")
    out = {"n": n, "hits": k, "H": H, "H_ci95": wilson(k, n)}
    for name in ("B", "Broad"):
        rates = sum(p[f"{name}_hits_per_set"] for p in parts) / max(n, 1)
        out[f"{name}_median"] = float(np.median(rates)); out[f"{name}_p95"] = float(np.percentile(rates, 95))
    out["pass_1_H_gt_Bp95"] = bool(H > out["B_p95"])
    out["pass_2_H_minus_Bmed_ge_0.15"] = bool(H - out["B_median"] >= 0.15)
    out["pass_3_H_gt_Broad_p95"] = bool(H > out["Broad_p95"])
    out["pass_all"] = out["pass_1_H_gt_Bp95"] and out["pass_2_H_minus_Bmed_ge_0.15"] and out["pass_3_H_gt_Broad_p95"]
    return out


def pooled_auc(per: list[tuple[dict, dict]], key: str, rkey: str) -> dict:
    """per = [(explore result, run random scores dict)], within-storm comparison, n-weighted."""
    use = [(e, r) for e, r in per if e.get("n", 0) and f"scores_{key}" in e]
    if not use:
        return {}
    ns = np.array([e["n"] for e, _ in use], float)
    point = float(sum(e["n"] * auc(e[f"scores_{key}"], r) for e, r in use) / ns.sum())
    rng = np.random.default_rng(SEED + 5)
    bs = []
    for _ in range(N_BOOT):
        v = 0.0
        for e, r in use:
            a = np.asarray(e[f"scores_{key}"]); b = np.asarray(r)
            v += e["n"] * auc(rng.choice(a, a.size), rng.choice(b, b.size))
        bs.append(v / ns.sum())
    return {"n": int(ns.sum()), "auc": point, "ci95": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
            "per_storm_n": [int(x) for x in ns]}


def strip(d):
    if isinstance(d, dict):
        return {k: strip(v) for k, v in d.items() if not (k.startswith("scores_") or k.endswith("_per_set"))}
    if isinstance(d, list):
        return [strip(x) for x in d]
    return d


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="_G1-burnv2")
    ap.add_argument("--release", default="R1.5")
    ap.add_argument("--label", default="burnv2")
    a = ap.parse_args()
    table = tolerant_lookup()
    folders = {s: f"gurugram_B_{a.release}_{ev}{a.tag}" for s, ev in STORMS.items()}
    folders.update({f"{s}_sens_{ev}": f"gurugram_B_{a.release}_{ev}{a.tag}" for s, ev in SENS_RUNS.items()})
    res = {"label": a.label, "runs": folders, "per_run": {}, "pooled": {}}
    GEOS = ("v4", "v3", "v1")
    pre = {g: [] for g in GEOS}
    expl = {g: [] for g in GEOS}
    for key, folder in folders.items():
        if not (RUNS / folder / "max_depth.npz").exists():
            res["per_run"][key] = {"missing": folder}
            continue
        storm = key.split("_sens_")[0]
        run = Run(folder)
        wet = {"domain": float(run.area[run.depth >= FLOOD_M].sum() / run.area.sum()),
               "builtup": float(run.area[(run.depth >= FLOOD_M) & (run.cls == 2)].sum() / run.area[run.cls == 2].sum()),
               "road": float(run.area[(run.depth >= FLOOD_M) & (run.cls == 6)].sum() / run.area[run.cls == 6].sum())}
        out = {"run": folder, "storm_reports": storm, "wet_fraction_ge_0.15m": wet,
               "random_median_depth50_m": {k: float(np.median(run.rs[k]["depth50"])) for k in run.rs}, "sets": {}}
        for geo in GEOS:
            rep, n = news_set(storm, geo, run.tree)
            p = run.prereg(rep)
            e = run.explore(rep[["x", "y"]].to_numpy(), rep.r.to_numpy())
            out["sets"][f"news_{geo}"] = {"counts": n, "prereg": {**prereg_summary([p]), "hits_rows": rep.location_text.tolist()},
                                          "explore": e, "severity": run.severity(rep, table),
                                          "rows": [{"location": q.location_text, "precision": q.geocode_precision,
                                                    "r": q.r, "depth50": e["scores_depth50"][i] if e.get("n") else None}
                                                   for i, (_, q) in enumerate(rep.iterrows())]}
            if "_sens_" not in key:
                pre[geo].append(p)
                expl[geo].append((e, run))
        xy, n = mcg_set(run.tree)
        out["sets"]["mcg152"] = {"counts": n, "explore": run.explore(xy)}
        for var in ("primary", "merge100m", "plus_nhai_dwarka"):
            xy, n = pump_set(run.tree, var)
            out["sets"][f"pumps_{var}"] = {"counts": n, "explore": run.explore(xy)}
        res["per_run"][key] = out
        print(key, folder, json.dumps({k: {kk: (round(vv, 3) if isinstance(vv, float) else vv)
                                            for kk, vv in v["explore"].items() if kk.startswith("auc_depth50") and "ci" not in kk}
                                       for k, v in out["sets"].items()}), flush=True)
    for geo in GEOS:
        if pre[geo]:
            res["pooled"][f"news_{geo}_prereg"] = prereg_summary(pre[geo])
            res["pooled"][f"news_{geo}_severity"] = {
                "n": sum(res["per_run"][s]["sets"][f"news_{geo}"]["severity"]["n"] for s in STORMS if "sets" in res["per_run"].get(s, {})),
                "exact": sum(res["per_run"][s]["sets"][f"news_{geo}"]["severity"]["exact"] for s in STORMS if "sets" in res["per_run"].get(s, {})),
                "tolerant": sum(res["per_run"][s]["sets"][f"news_{geo}"]["severity"]["tolerant"] for s in STORMS if "sets" in res["per_run"].get(s, {}))}
            for metric, rk in (("depth50", "depth50"), ("lattice50", "lattice50"), ("mean50", "mean50")):
                for k in ("builtup", "road"):
                    res["pooled"][f"news_{geo}_auc_{metric}_vs_{k}"] = pooled_auc([(e, r.rs[k][rk]) for e, r in expl[geo]], metric, rk)
            for k in ("builtup", "road"):
                res["pooled"][f"news_{geo}_auc_precision_radius_vs_{k}"] = pooled_auc(
                    [(e, e.get(f"scores_rand_precision_radius_{k}", [])) for e, _r in expl[geo]], "precision_radius", None)
    for setname in ("mcg152", "pumps_primary", "pumps_merge100m", "pumps_plus_nhai_dwarka"):
        vals = {k: [res["per_run"][s]["sets"][setname]["explore"][k] for s in STORMS if "sets" in res["per_run"].get(s, {})]
                for k in ("auc_depth50_vs_builtup", "auc_depth50_vs_road", "auc_lattice50_vs_builtup", "auc_lattice50_vs_road")}
        res["pooled"][f"{setname}_mean_over_storms"] = {k: float(np.mean(v)) if v else None for k, v in vals.items()}
    ref = res["per_run"].get("G2025_0709", {}).get("sets")
    if ref:
        c1 = all(ref["mcg152"]["explore"][f"auc_depth50_vs_{k}_ci95"][0] > 0.5 for k in ("builtup", "road"))
        c2 = all(ref["pumps_primary"]["explore"][f"auc_depth50_vs_{k}_ci95"][0] > 0.5 for k in ("builtup", "road"))
        c3 = all(res["pooled"].get(f"news_v4_auc_depth50_vs_{k}", {}).get("ci95", [0, 0])[1] >= 0.5 for k in ("builtup", "road"))
        res["decision_A4"] = {"1_mcg_ci_lower_gt_0.5": c1, "2_pumps_ci_lower_gt_0.5": c2,
                              "3_news_v4_pooled_not_reversed": c3, "run_S2_S3": bool(c1 and c2 and c3),
                              "complete": all("sets" in res["per_run"].get(s, {}) for s in STORMS)}
    out = ROOT / f"derived/validation_scores_{a.label}.json"
    full = ROOT / f"derived/validation_scores_{a.label}_with_scores.json"
    full.write_text(json.dumps(res, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))
    out.write_text(json.dumps(strip(res), indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))
    print(json.dumps(strip(res["pooled"]), indent=1, default=str))
    print(json.dumps(res.get("decision_A4"), indent=1))


if __name__ == "__main__":
    main()
