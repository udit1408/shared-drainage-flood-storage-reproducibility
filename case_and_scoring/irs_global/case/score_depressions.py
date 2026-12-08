"""Terrain-consistency check (NOT observational validation): does modelled flooding sit where the terrain says water must pond?

    ~/miniconda3/envs/hec-hydrology/bin/python case/score_depressions.py [city ...]  -> derived/share/depression_check.csv/.json

Static inputs only (derived/<city>/static.npz): fill depth = z_filled - z_bed (priority-flood fill of the model terrain,
case/hydro.py), HAND (height above the nearest drainage cell). Model: the B x1.0 design-storm run (event maximum depth,
>= 0.15 m = flooded). Built-up = WorldCover class 2 cells inside the model domain with a mesh cell.
Per city:
- A = built-up area; F = flooded built-up area (max depth >= 0.15 m).
- T = built-up cells in a filled depression (fill depth >= 0.10 m) or at low HAND (< 1 m); also each criterion alone.
- share of F in T, share of A in T, enrichment ratio = (F in T / F) / (A in T / A). Ratio > 1: flooded built-up is more
  often in depressions / low HAND than built-up in general.
- Spearman correlation between fill depth and modelled max depth over land cells in depressions (fill depth >= 0.10 m,
  non-channel) and over built-up cells in depressions.
"""

from __future__ import annotations

import csv
import json
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import REPO  # noqa: E402

CITIES = ["ahmedabad", "bangalore", "bangkok", "dar_es_salaam", "dhaka", "dubai", "gurugram", "houston", "jakarta", "manila",
          "porto_alegre", "surat"]
FILL_MIN, HAND_MAX, FLOOD = 0.10, 1.0, 0.15


def pick_run(city):
    runs = REPO / "derived" / city / "runs"
    for pat in (rf"^{city}_B_R1\.5_x1\.0(_[a-z]+)?$", rf"^{city}_B_R1\.5_x1\.0_EXP-seamsl$"):
        for d in sorted(runs.glob(f"{city}_B_R1.5_x1.0*")):
            if re.match(pat, d.name) and (d / "summary.json").exists():
                return d
    return None


def spearman(a, b):
    from scipy.stats import spearmanr
    if a.size < 10:
        return float("nan"), a.size
    return float(spearmanr(a, b)[0]), int(a.size)


def one(city):
    rd = pick_run(city)
    if rd is None:
        return {"city": city, "note": "no B x1.0 run"}
    st = np.load(REPO / "derived" / city / "static.npz")
    g = json.loads(str(st["grid"]))
    cells = np.load(rd / "cells.npz")
    hmax = np.load(rd / "max_depth.npz")["max_depth"].astype(float)
    dep = np.full(g["ny"] * g["nx"], np.nan)
    np.fmax.at(dep, cells["pixel"], hmax)
    dep = dep.reshape(g["ny"], g["nx"])
    mesh = np.isfinite(dep)
    fill = (st["z_filled"].astype(float) - st["z_bed"].astype(float))
    hand = st["hand"].astype(float)
    chan = st["channel"].astype(bool) | st["bwater"].astype(bool)
    built = (st["cls"] == 2) & st["domain"] & mesh & ~chan
    dp = (fill >= FILL_MIN) & ~chan
    lh = (hand < HAND_MAX) & np.isfinite(hand) & ~chan
    flooded = built & (dep >= FLOOD)
    out = {"city": city, "run": rd.name, "built_px": int(built.sum()), "flooded_built_px": int(flooded.sum()),
           "flooded_share_of_built": float(flooded.sum() / max(built.sum(), 1))}
    for name, t in (("depression_or_lowHAND", dp | lh), ("depression", dp), ("lowHAND", lh)):
        a = (built & t).sum() / max(built.sum(), 1)
        f = (flooded & t).sum() / max(flooded.sum(), 1)
        out[name] = {"share_all_built": float(a), "share_flooded_built": float(f),
                     "enrichment": float(f / a) if a > 0 else float("nan")}
    sel = dp & mesh
    out["spearman_fill_vs_maxdepth_land_depressions"] = dict(zip(("rho", "n"), spearman(fill[sel], dep[sel])))
    sel = dp & built
    out["spearman_fill_vs_maxdepth_builtup_depressions"] = dict(zip(("rho", "n"), spearman(fill[sel], dep[sel])))
    return out


def main():
    cities = sys.argv[1:] or CITIES
    res = [one(c) for c in cities]
    out = REPO / "derived/share"
    (out / "depression_check.json").write_text(json.dumps(res, indent=1))
    with open(out / "depression_check.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["city", "run", "built_km2", "flooded_share_of_built", "share_all_built_in_T", "share_flooded_built_in_T",
                    "enrichment_T", "enrichment_depr", "enrichment_lowHAND", "rho_land_depr", "n_land_depr", "rho_built_depr", "n_built_depr"])
        for r in res:
            if "note" in r:
                continue
            w.writerow([r["city"], r["run"], round(r["built_px"] * 900 / 1e6, 1), round(r["flooded_share_of_built"], 3),
                        round(r["depression_or_lowHAND"]["share_all_built"], 3), round(r["depression_or_lowHAND"]["share_flooded_built"], 3),
                        round(r["depression_or_lowHAND"]["enrichment"], 2), round(r["depression"]["enrichment"], 2),
                        round(r["lowHAND"]["enrichment"], 2), round(r["spearman_fill_vs_maxdepth_land_depressions"]["rho"], 2),
                        r["spearman_fill_vs_maxdepth_land_depressions"]["n"],
                        round(r["spearman_fill_vs_maxdepth_builtup_depressions"]["rho"], 2),
                        r["spearman_fill_vs_maxdepth_builtup_depressions"]["n"]])
    print(open(out / "depression_check.csv").read())


if __name__ == "__main__":
    main()
