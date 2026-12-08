"""IRS indices for a global-tier city (same definitions as irs_surat/case/irs_on_mesh.py), exposure by zone, receiver ratio.

    ~/.venvs/floodastra-plus/bin/python case/irs.py dhaka [--release R1.5] [--scales 0.5,1,2]

For each storm size with B and S2/S3 runs:
- donor relief = -(net change of flooded volume / area on built-up cells), threshold 0.05 m;
- receiver accommodation = net change on designated-receiver cells;
- net non-designated relief = -(net change on cropland + vegetated + bare);  + = neighbours helped, - = burdened;
- gross unintended = newly flooded area / volume increase on non-designated cells.
Two depth bases: "max" = event maximum depth (as Surat); "event" = maximum minus the initial (lake-at-rest) depth, i.e.
only what the storm adds above the river/tide fill present at t = 0.
Receiver ratio = receiver capacity (area x deepening) / water displaced by the wall, the latter = in B, the sum over the
urban-channel bank edges whose land cell is dry at t = 0, of each edge's positive net channel -> land volume (the
overbank spill the S2 wall stops; edges inside the antecedent river water are left out). Effective capacity: only the
receiver cells dry at t = 0 (outside the antecedent river water).
RECONNECTED (S4) channel footprint: counted as water/channel in every scenario (same classes for all).
Exposure: people (GHS-POP) and buildings (MS footprints) in burden cells (newly flooded or >= 0.05 m deeper) and relief
cells (newly dry or >= 0.05 m shallower) vs B, by receptor group.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _engine  # noqa: F401,E402
from floodastra.outputs.accounting import compare_fields  # noqa: E402

from common import CLASS_NAMES, N_CLASSES, NONDESIGNATED, derived, load_city  # noqa: E402

GROUPS = {"donor (built-up)": [2], "designated receiver": [0], "non-designated": NONDESIGNATED}


def load(run: Path, basis: str):
    m = np.load(run / "max_depth.npz")["max_depth"].astype(np.float64)
    if basis == "event":
        m = np.maximum(m - np.load(run / "final_depth.npz")["h0"].astype(np.float64), 0.0)
    return m


def indices(hs, hb, cls, area, thr):
    c = compare_fields(hs, hb, cls, area, N_CLASSES, thr)
    nd = NONDESIGNATED
    return {"donor_relief_area_km2": float(-c["net_area_change_m2"][2] / 1e6),
            "donor_relief_volume_mm3": float(-c["net_volume_change_m3"][2] / 1e6),
            "accommodation_area_km2": float(c["net_area_change_m2"][0] / 1e6),
            "accommodation_volume_mm3": float(c["net_volume_change_m3"][0] / 1e6),
            "net_nondesignated_relief_area_km2": float(-c["net_area_change_m2"][nd].sum() / 1e6),
            "net_nondesignated_relief_volume_mm3": float(-c["net_volume_change_m3"][nd].sum() / 1e6),
            "gross_unintended_area_km2": float(c["gross_newly_flooded_area_m2"][nd].sum() / 1e6),
            "gross_unintended_volume_mm3": float(c["gross_volume_increase_m3"][nd].sum() / 1e6),
            "water_class_net_volume_mm3": float(c["net_volume_change_m3"][1] / 1e6)}


def exposure(hs, hb, cls, people, bld, thr):
    burden = ((hs >= thr) & (hb < thr)) | ((hb >= thr) & (hs - hb >= thr))
    relief = ((hb >= thr) & (hs < thr)) | ((hs >= thr) & (hb - hs >= thr))
    out = {}
    for g, k in GROUPS.items():
        sel = np.isin(cls, k)
        out[g] = {"people_burden": int(people[burden & sel].sum()), "people_relief": int(people[relief & sel].sum()),
                  "buildings_burden": int(bld[burden & sel].sum()), "buildings_relief": int(bld[relief & sel].sum())}
    return out


def _spill_dry_land(city, sc, run_b, static_tag=""):
    """Sum of positive per-edge net channel -> land volumes in B over the wall edges whose land cell is dry at t = 0
    (edges inside the antecedent river water carry a stage-driven through-flow that no wall would stop)."""
    import scenarios as scn

    p = run_b / "wall_edge_net_m3.npy"
    if not p.exists():
        return {"spill_m3": None, "edges": None}
    net = np.load(p)
    stage_key = json.loads((run_b / "summary.json").read_text())["case_meta"]["boundary"].get("stage_key", "level_m")
    case = scn.build(city, "B", sc, stage_key=stage_key, static_tag=static_tag)
    t = case.topology_host
    L = np.asarray(t.edge_left_cell)[case.wall_edges]
    R = np.asarray(t.edge_right_cell)[case.wall_edges]
    land = np.where(case.wall_sign > 0, R, L)
    dry = case.h0[land] <= 0.0
    return {"spill_m3": float(net[dry & (net > 0)].sum()), "edges": int(dry.sum())}


def gev_return_period(depth, g):
    """1 / P(X > depth) for the scipy-parameterised GEV (shape c, loc, scale) without scipy."""
    c, loc, sc = g["shape_scipy_c"], g["loc"], g["scale"]
    z = (depth - loc) / sc
    if abs(c) < 1e-9:
        cdf = np.exp(-np.exp(-z))
    else:
        t = 1.0 - c * z
        cdf = np.exp(-t ** (1.0 / c)) if t > 0 else (1.0 if c > 0 else 0.0)
    return float(1.0 / max(1.0 - cdf, 1e-12))


def crossover(res, rd):
    """Storm size where S3 net non-designated relief (event basis) changes sign, by linear interpolation between the
    neighbouring sizes run; depth and GEV return period of that size."""
    pts = sorted((float(k[1:]), e["scenarios"]["S3"]["event"]["net_nondesignated_relief_volume_mm3"])
                 for k, e in res["sizes"].items() if "S3" in e["scenarios"])
    for (x0, y0), (x1, y1) in zip(pts[:-1], pts[1:]):
        if y0 < 0 <= y1:
            x = x0 + (0 - y0) * (x1 - x0) / (y1 - y0)
            dep = x * rd["design_depth_mm"]
            return {"size": x, "depth_mm": dep, "return_period_yr": gev_return_period(dep, rd["gev"]),
                    "bracket": [x0, x1], "rule": "linear interpolation of S3 net non-designated relief (event basis)"}
    return {"size": None, "points": pts}


def _run_dir(d, name):
    """Run folder, or the same run made on GPU host A (_liberty, formerly _dgx) or GPU host B (_opulence)."""
    p = d / "runs" / name
    for host in ("", "_liberty", "_dgx", "_opulence", "_arc", "_mac"):   # GPU host A (formerly _dgx), GPU host B, GPU host C, Mac runner
        if (d / "runs" / (name + host)).exists():
            return d / "runs" / (name + host)
    return p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("city")
    ap.add_argument("--release", default="R1.5")
    ap.add_argument("--scales", default="0.5,1,1.5,2")
    ap.add_argument("--tag", default="", help="suffix of the S2/S3 runs, e.g. _EXP-flapgate")
    ap.add_argument("--static-tag", default="", help="variant static layers static<tag>.npz (DEM sensitivity)")
    ap.add_argument("--btag", default="", help="suffix of the B run (default none)")
    ap.add_argument("--classes-from", default="B", choices=["B", "S3", "S4"],
                    help="receptor classes from the B run (default) or the S3 run (receiver variants run only S3)")
    ap.add_argument("--scen", default="S2,S3,S4")
    a = ap.parse_args()
    c = load_city(a.city)
    d = derived(c)
    thr = c["irs_threshold_m"]
    rd = json.loads((d / "rain_design.json").read_text())
    res = {"city": c["name"], "release": a.release, "threshold_m": thr, "class_names": CLASS_NAMES, "sizes": {}}
    for sc in [float(x) for x in a.scales.split(",")]:
        runs = {s: _run_dir(d, f"{c['name']}_{s}_{a.release}_x{sc:.1f}{a.tag if s != 'B' else a.btag}") for s in ("B", "S2", "S3", "S4")}
        if not (runs["B"] / "summary.json").exists():
            continue
        cells = np.load(runs[a.classes_from] / "cells.npz")
        cls, area = cells["classes"].copy(), cells["cell_area"]
        stc = np.load(d / f"static{a.static_tag}.npz")
        recon_fp = 0.0
        if "recon_cells" in stc.files and stc["recon_cells"].any():
            # RECONNECTED channel footprint counted as water/channel in every scenario (same classes for all): the
            # dug channels are not land that floods
            fp = stc["recon_cells"].ravel()[cells["pixel"]]
            cls[fp] = 1
            recon_fp = float(area[fp].sum() / 1e6)
        sb = json.loads((runs["B"] / "summary.json").read_text())
        spill = sb["flux_lines_m3"].get("urban_channel_banks", {})
        cap = float(area[cls == 0].sum() * c["receiver"]["deepen_m"])
        spill_dry = _spill_dry_land(a.city, sc, runs["B"], a.static_tag)
        h0b = np.load(runs["B"] / "final_depth.npz")["h0"]
        cap_eff = float(area[(cls == 0) & (h0b <= 0)].sum() * c["receiver"]["deepen_m"])
        entry = {"depth_mm": sc * rd["design_depth_mm"],
                 "return_period_yr": rd["storm_sizes"].get(f"x{sc:.1f}", {}).get("return_period_yr"),
                 "B_flooded_km2": float(area[load(runs["B"], "max") >= thr].sum() / 1e6),
                 "B_mass_residual_rel": sb["ledger_m3"]["mass_residual_rel_to_rain"],
                 "receiver_capacity_m3": cap,
                 "recon_footprint_as_channel_km2": recon_fp,
                 "wall_displaced_m3": spill_dry["spill_m3"],
                 "wall_edges_dry_land_at_t0": spill_dry["edges"],
                 "B_spill_all_wall_edges_m3": spill.get("spill_pos_edges_m3"),
                 "B_land_to_channel_m3_at_wall_edges": spill.get("inflow_neg_edges_m3"),
                 "B_net_channel_to_land_m3": spill.get("net_m3"),
                 "receiver_ratio": cap / spill_dry["spill_m3"] if spill_dry["spill_m3"] else None,
                 "receiver_capacity_effective_m3": cap_eff,
                 "receiver_ratio_effective": cap_eff / spill_dry["spill_m3"] if spill_dry["spill_m3"] else None,
                 "scenarios": {}}
        for s in a.scen.split(","):
            if not (runs[s] / "summary.json").exists():
                continue
            ss = json.loads((runs[s] / "summary.json").read_text())
            e = {"mass_residual_rel": ss["ledger_m3"]["mass_residual_rel_to_rain"], "wall_check": ss.get("wall_check")}
            for basis in ("max", "event"):
                hb, hs = load(runs["B"], basis), load(runs[s], basis)
                e[basis] = indices(hs, hb, cls, area, thr)
                e[f"exposure_{basis}"] = exposure(hs, hb, cls, cells["people"], cells["buildings"], thr)
            entry["scenarios"][s] = e
        res["sizes"][f"x{sc:.1f}"] = entry
    res["crossover"] = crossover(res, rd)
    out = d / f"irs_{c['name']}_{a.release}{a.tag}.json"
    out.write_text(json.dumps(res, indent=1))
    # compact table
    rows = ["size,depth_mm,T_yr,scen,basis,donor_relief_Mm3,accommodation_Mm3,net_nondes_relief_Mm3,gross_unintended_Mm3,"
            "gross_unintended_km2,receiver_ratio,receiver_ratio_effective"]
    for k, e in res["sizes"].items():
        for s, v in e["scenarios"].items():
            for basis in ("max", "event"):
                x = v[basis]
                rows.append(f"{k},{e['depth_mm']:.0f},{e['return_period_yr'] or float('nan'):.0f},{s},{basis},"
                            f"{x['donor_relief_volume_mm3']:.3f},{x['accommodation_volume_mm3']:.3f},"
                            f"{x['net_nondesignated_relief_volume_mm3']:.3f},{x['gross_unintended_volume_mm3']:.3f},"
                            f"{x['gross_unintended_area_km2']:.2f},{e['receiver_ratio'] or float('nan'):.2f},"
                            f"{e['receiver_ratio_effective'] or float('nan'):.2f}")
    (d / f"irs_{c['name']}_{a.release}{a.tag}.csv").write_text("\n".join(rows) + "\n")
    print("\n".join(rows))


if __name__ == "__main__":
    main()
