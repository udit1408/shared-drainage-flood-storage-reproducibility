"""Modelled depth at named underpasses, before/after the A4 underpass fixes (25 Oct 2026).

    python case/underpass_depth_table.py label=run_folder [label=run_folder ...]   -> derived/underpass_depth_table.json

Per site: maximum max-depth over case cells whose centroid lies within 15 m of the burned chain(s) of that name
(burn v2 chain geometry, case/terrain_burn.chain_geoms), and the 90th percentile over the same cells. Sites that are
not burned (Medanta-Jharsa, Naharpur, Mahavir) are scored within 50 m of their pin. Reported depths from the news
files where a depth was stated.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import shapely
from pyproj import Transformer
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parent))
import terrain_burn as tb  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "derived/floodastra_runs"
T = Transformer.from_crs(4326, 32643, always_xy=True)
SITES = [("Signature Tower", "Signature Tower Chowk Underpass"), ("Golf Course Rd", "Golf Course Road Underpass"),
         ("Hero Honda", "Hero Honda Underpass"), ("Bajghera", "Bajghera Road Underpass"),
         ("Sikandarpur", "Sikandarpur Underpass"), ("MG Road", "MG Road Underpass"),
         ("Subhash Chowk", "Shubhash Chowk Underpass"), ("Rajiv Chowk", "Rajiv Chowk Underpass"),
         ("Dhanwapur", "Dhanwapur Road"), ("Vatika (burn v2)", "Sohna Road")]
PINS = [("Medanta-Jharsa (not burned)", 28.439, 77.041), ("Naharpur Rupa (not burned; v4 locality pin)", None, None),
        ("Mahavir Chowk (not burned; PWD pump pin)", 28.463796, 77.0334711)]
REPORTED = {"Subhash Chowk": "0.76 m (2.5 ft, Jul 2025); 0.91 m (3 ft, Aug 2026)"}


def main(args: list[str]) -> None:
    chains = tb.chain_geoms("v2")
    import pandas as pd
    v4 = pd.read_csv(ROOT / "observations/news_reports_G2026_0824_geocoded_v4.csv")
    nah = v4[v4.location_text.str.contains("ahrpur|aharpur", case=False, na=False)]
    pins = []
    for name, la, lo in PINS:
        if la is None and len(nah) and nah.lat.notna().any():
            la, lo = float(nah.lat.dropna().iloc[0]), float(nah.lon.dropna().iloc[0])
        pins.append((name, la, lo))
    out = {"rule": __doc__, "runs": {}, "sites": [s[0] for s in SITES] + [p[0] for p in pins], "reported": REPORTED}
    for a in args:
        label, folder = a.split("=", 1)
        run = RUNS / folder
        d = np.load(run / "max_depth.npz")["max_depth"].astype(float)
        em = np.load(run / "element_map.npy")
        cent = np.load(ROOT / "inputs/mesh/citywide_anuga_mesh_arrays.npz")["centroids_world"][np.flatnonzero(em >= 0)]
        tree = cKDTree(cent)
        res = {}
        for site, nm in SITES:
            idx = set()
            for c in chains:
                if nm in c["name"]:
                    for s in np.linspace(0, c["length_m"], max(int(c["length_m"] / 5), 2)):
                        idx.update(tree.query_ball_point(c["line"].interpolate(s).coords[0], 15.0))
            idx = np.array(sorted(idx))
            res[site] = {"max_m": float(d[idx].max()), "p90_m": float(np.percentile(d[idx], 90)), "cells": int(idx.size)} if idx.size else None
        for site, la, lo in pins:
            if la is None:
                res[site] = None
                continue
            idx = tree.query_ball_point(T.transform(lo, la), 50.0)
            res[site] = {"max_m": float(d[idx].max()), "p90_m": float(np.percentile(d[idx], 90)), "cells": len(idx)} if idx else None
        out["runs"][label] = {"folder": folder, "depth": res}
    p = ROOT / "derived/underpass_depth_table.json"
    old = json.loads(p.read_text()) if p.exists() else {}
    old.setdefault("runs", {}).update(out["runs"])
    out["runs"] = old["runs"]
    p.write_text(json.dumps(out, indent=1))
    labs = list(out["runs"])
    print("site".ljust(44) + "".join(l[:16].rjust(17) for l in labs))
    for site in out["sites"]:
        print(site[:44].ljust(44) + "".join(
            (f"{out['runs'][l]['depth'][site]['max_m']:.2f}" if out["runs"][l]["depth"].get(site) else "-").rjust(17) for l in labs))


if __name__ == "__main__":
    main(sys.argv[1:])
