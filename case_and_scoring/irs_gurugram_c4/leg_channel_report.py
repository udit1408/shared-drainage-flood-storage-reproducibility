"""Legs as drain links (before) vs legs as 1D channels with bank exchange (after, A5): water balance, leg filling and
overtopping, flooded area, validation AUCs; shareable PNG.

    python case/leg_channel_report.py BEFORE_RUN AFTER_RUN [--scores-before derived/validation_scores_burnv2b.json]
                                                           [--scores-after derived/validation_scores_legchannel.json]

Exploratory, post hoc (PREREGISTRATION.md A5). Needs shapely and matplotlib (the floodastra-plus venv).
Writes derived/legchannel_<after run>.json and derived/share/gurugram_legs_channel_<event>.png.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "derived/floodastra_runs"
LEG_NAMES = {419: "Leg 1", 307: "Leg 2", 202: "Leg 3 (Badshahpur)", 486: "Leg 4"}
WET_M, NEAR_M = 0.15, 250.0
M = 1e6


def load(folder: str) -> dict:
    run = RUNS / folder
    em = np.load(run / "element_map.npy")
    d = {"folder": folder, "summary": json.loads((run / "summary.json").read_text()),
         "depth": np.load(run / "max_depth.npz")["max_depth"].astype(np.float64), "cls": np.load(run / "classes.npy"),
         "area": np.load(run / "cell_area.npy"), "drain": dict(np.load(run / "drain_nodes.npz")),
         "cent": np.load(ROOT / "inputs/mesh/citywide_anuga_mesh_arrays.npz")["centroids_world"][np.flatnonzero(em >= 0)]}
    if (run / "legs.npz").exists():
        d["legs"] = dict(np.load(run / "legs.npz"))
    return d


def balance(d: dict, net: dict, trunk: np.ndarray) -> dict:
    led, dn = d["summary"]["ledger_m3"], d["drain"]
    prod = net["production_node_index"]
    out = {"rain": (led["rain_m3"] + led.get("leg_rain_m3", 0.0)) / M, "drain_capture": led["drain_capture_m3"] / M,
           "drain_return": led["drain_return_m3"] / M,
           "street_node_overflow": float(dn["node_overflow_m3"][~trunk].sum() / M),
           "trunk_node_overflow": float(dn["node_overflow_m3"][trunk].sum() / M),
           "perimeter_outflow": -led["boundary_net_m3"] / M, "infiltration": led["infiltration_m3"] / M,
           "surface_end": led["surface_volume_m3"] / M, "mass_residual_rel": led["mass_residual_rel"]}
    legs_out = {v: 0.0 for v in LEG_NAMES.values()}
    if "legs" in d:
        for i, name in enumerate(LEG_NAMES.values()):
            legs_out[name] = float(d["legs"]["outlet_m3"][i] / M)
        out.update({"leg_rain": led["leg_rain_m3"] / M, "leg_from_drains": led["leg_from_drains_m3"] / M,
                    "leg_lateral_in": float(d["legs"]["pair_in_m3"].sum() / M),
                    "leg_overtop_out": float(d["legs"]["pair_out_m3"].sum() / M), "leg_end_storage": led["leg_storage_m3"] / M,
                    "system_residual_rel": led["system_residual_rel"]})
        other = 0.0
        for o, v in zip(dn["outfall_nodes"], dn["outfall_volume_m3"]):
            if not trunk[o]:
                other += v
        out["other_drain_outfalls"] = other / M
    else:
        other = 0.0
        for o, v in zip(dn["outfall_nodes"], dn["outfall_volume_m3"]):
            name = LEG_NAMES.get(int(prod[o]))
            if name:
                legs_out[name] += float(v / M)
            else:
                other += v
        out["other_drain_outfalls"] = other / M
    out["leg_outlets"] = legs_out
    out["leg_outlets_total"] = sum(legs_out.values())
    return out


def flooded(d: dict, keep: np.ndarray, near: np.ndarray) -> dict:
    a, wet, cls = d["area"], d["depth"] >= WET_M, d["cls"]
    out = {}
    for name, m in (("domain", keep), ("builtup", keep & (cls == 2)), ("road", keep & (cls == 6)),
                    (f"within_{NEAR_M:g}m_of_legs", keep & near), (f"builtup_within_{NEAR_M:g}m", keep & near & (cls == 2)),
                    (f"road_within_{NEAR_M:g}m", keep & near & (cls == 6))):
        out[name] = {"km2": float(a[m & wet].sum() / 1e6), "share": float(a[m & wet].sum() / max(a[m].sum(), 1e-9))}
    return out


def scores(path: Path | None) -> dict:
    if path is None or not path.exists():
        return {}
    r = json.loads(path.read_text())["per_run"].get("G2025_0709", {}).get("sets", {})
    out = {}
    for key, label in (("mcg152", "MCG 152"), ("pumps_primary", "Pumps 35"), ("news_v4", "News v4 (Jul 2025)")):
        if key in r:
            e = r[key]["explore"]
            out[label] = {k: e.get(f"auc_depth50_vs_{k}") for k in ("builtup", "road")}
            out[label].update({f"{k}_ci95": e.get(f"auc_depth50_vs_{k}_ci95") for k in ("builtup", "road")})
            out[label]["n"] = e.get("n")
    return out


def main() -> None:
    import shapely

    ap = argparse.ArgumentParser()
    ap.add_argument("before")
    ap.add_argument("after")
    ap.add_argument("--scores-before", default=str(ROOT / "derived/validation_scores_burnv2b.json"))
    ap.add_argument("--scores-after", default=str(ROOT / "derived/validation_scores_legchannel.json"))
    a = ap.parse_args()
    b, n = load(a.before), load(a.after)
    net = dict(np.load(ROOT / "derived/drains/storm_trunk_network.npz"))
    tr = net["link_family"] == "trunk"
    trunk = np.zeros(net["node_x_m"].size, bool)
    trunk[np.concatenate([net["link_from"][tr], net["link_to"][tr]])] = True
    lg = n["legs"]
    real = lg["node_leg"] >= 0
    fp = np.zeros(n["area"].size, bool)
    fp[lg["footprint_cells"]] = True
    keep = ~fp                                              # same cells in both runs (footprint excluded from both)
    pts = shapely.points(n["cent"])
    lines = shapely.multilinestrings([np.stack([lg["node_xy"][u], lg["node_xy"][v]])
                                      for u, v in zip(lg["link_up"], lg["link_dn"]) if lg["node_leg"][v] >= 0])
    near = shapely.dwithin(pts, lines, NEAR_M)

    bank = lg["node_wall_crest_min_m"] - n["summary"]["options"]["LEG_WALL_M"] - lg["node_invert_m"]
    depth = lg["node_max_level_m"] - lg["node_invert_m"]
    fill = depth / np.maximum(bank, 0.1)
    over = lg["node_max_level_m"] > lg["node_wall_crest_min_m"]
    res = {"before": a.before, "after": a.after, "event": n["summary"]["event"],
           "balance_M_m3": {"before": balance(b, net, trunk), "after": balance(n, net, trunk)},
           "flooded_ge_0.15m": {"before": flooded(b, keep, near), "after": flooded(n, keep, near)},
           "leg_results": n["summary"]["leg_results"], "legs_setup": n["summary"]["changes"]["legs"],
           "leg_fill": {name: {"max_depth_m_p50": float(np.nanmedian(depth[lg["node_leg"] == i])),
                               "fill_to_bank_p50_p90_max": np.nanpercentile(fill[lg["node_leg"] == i], [50, 90, 100]).tolist(),
                               "length_overtopping_wall_km": float(lg["node_plan_length_m"][(lg["node_leg"] == i) & over].sum() / 1e3)}
                        for i, name in enumerate(LEG_NAMES.values())},
           "validation_auc_depth50": {"before": scores(Path(a.scores_before)), "after": scores(Path(a.scores_after))}}
    dd = n["depth"] - b["depth"]
    res["max_depth_change_m"] = {"within_250m_of_legs_mean": float(np.average(dd[keep & near], weights=n["area"][keep & near])),
                                 "elsewhere_mean": float(np.average(dd[keep & ~near], weights=n["area"][keep & ~near])),
                                 "cells_deeper_by_gt_0.1m_km2": float(n["area"][keep & (dd > 0.1)].sum() / 1e6),
                                 "cells_shallower_by_gt_0.1m_km2": float(n["area"][keep & (dd < -0.1)].sum() / 1e6)}
    out = ROOT / f"derived/legchannel_{Path(a.after).name}.json"
    out.write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))
    plot(res, b, n, keep, fill, over)


def plot(res: dict, b: dict, n: dict, keep: np.ndarray, fill: np.ndarray, over: np.ndarray) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import TwoSlopeNorm

    lg = n["legs"]
    real = lg["node_leg"] >= 0
    fig = plt.figure(figsize=(16, 13))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.25, 1.0], hspace=0.12, wspace=0.08)
    ax = fig.add_subplot(gs[0, 0])
    wetb = keep & (b["depth"] >= WET_M)
    ax.scatter(*b["cent"][wetb].T, s=0.03, c="#c6dbef", lw=0, rasterized=True)
    sc = ax.scatter(*lg["node_xy"][real].T, c=np.clip(fill[real], 0, 1.2), s=4, cmap="viridis", vmin=0, vmax=1.2, lw=0)
    po = lg["pair_out_m3"]
    m = po > 10.0
    cell_xy = n["cent"][lg["pair_cell"][m]]
    ax.scatter(*cell_xy.T, s=2 + 80 * np.sqrt(po[m] / max(po.max(), 1.0)), c="#d7301f", alpha=0.5, lw=0,
               label="overtopping out of the leg (size ∝ √volume)")
    ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
    cb = fig.colorbar(sc, ax=ax, fraction=0.035, pad=0.01)
    cb.set_label("peak depth / bank depth (1 = full to the bank)")
    ax.legend(loc="lower left", fontsize=8)
    ax.set_title(f"After: legs as 1D channels, {res['legs_setup']['side_inlets']} side inlets >= "
                 f"{res['legs_setup']['inlet_spacing_m']:g} m apart. Peak fill and overtopping", fontsize=10)

    ax = fig.add_subplot(gs[0, 1])
    dd = n["depth"] - b["depth"]
    show = keep & (np.abs(dd) > 0.02)
    o = np.argsort(np.abs(dd[show]))
    s2 = ax.scatter(*n["cent"][show][o].T, c=dd[show][o], s=0.15, cmap="RdBu_r", norm=TwoSlopeNorm(0, -0.5, 0.5),
                    lw=0, rasterized=True)
    ax.plot(*lg["node_xy"][real].T, ",", c="k", alpha=0.4)
    ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
    cb = fig.colorbar(s2, ax=ax, fraction=0.035, pad=0.01, extend="both")
    cb.set_label("max depth after − before (m)")
    ax.set_title("Change in modelled maximum flood depth", fontsize=10)

    ax = fig.add_subplot(gs[1, 0])
    bb, ba = res["balance_M_m3"]["before"], res["balance_M_m3"]["after"]
    labels = ["captured by\nstreet inlets", "returned by\nmanholes", "street-node\noverflow", "out via\nleg outlets",
              "leg lateral\ninflow", "leg overtopping\nout"]
    vb = [bb["drain_capture"], bb["drain_return"], bb["street_node_overflow"], bb["leg_outlets_total"], 0, 0]
    va = [ba["drain_capture"], ba["drain_return"], ba["street_node_overflow"], ba["leg_outlets_total"],
          ba["leg_lateral_in"], ba["leg_overtop_out"]]
    x = np.arange(len(labels))
    ax.bar(x - 0.2, vb, 0.4, color="#9e9e9e", label="before (legs = drain links)")
    ax.bar(x + 0.2, va, 0.4, color="#2b8cbe", label="after (legs = channels)")
    for xi, v1, v2 in zip(x, vb, va):
        ax.text(xi - 0.2, v1, f"{v1:.1f}", ha="center", va="bottom", fontsize=7)
        ax.text(xi + 0.2, v2, f"{v2:.1f}", ha="center", va="bottom", fontsize=7)
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=8); ax.set_ylabel("M m³ (cumulative, 12 h)")
    ax.legend(fontsize=8)
    ax.set_title(f"Water balance, rain {ba['rain']:.1f} M m³.\nLeg outlets (after, M m³): " + ", ".join(
        f"{k.split(' (')[0]} {v:.2f}" for k, v in ba["leg_outlets"].items()), fontsize=9)

    ax = fig.add_subplot(gs[1, 1])
    vb_, va_ = res["validation_auc_depth50"]["before"], res["validation_auc_depth50"]["after"]
    fb, fa = res["flooded_ge_0.15m"]["before"], res["flooded_ge_0.15m"]["after"]
    names = [k for k in vb_ if k in va_]
    rows = []
    for k in names:
        for ref in ("builtup", "road"):
            rows.append((f"{k}\nvs {ref}", vb_[k][ref], va_[k][ref], vb_[k][f"{ref}_ci95"], va_[k][f"{ref}_ci95"]))
    x = np.arange(len(rows))
    for i, (lab, v1, v2, c1, c2) in enumerate(rows):
        ax.errorbar(i - 0.12, v1, yerr=[[v1 - c1[0]], [c1[1] - v1]], fmt="o", c="#9e9e9e", capsize=3)
        ax.errorbar(i + 0.12, v2, yerr=[[v2 - c2[0]], [c2[1] - v2]], fmt="o", c="#2b8cbe", capsize=3)
        ax.text(i + 0.18, v2, f"{v2:.2f}", fontsize=7, va="center")
        ax.text(i - 0.18, v1, f"{v1:.2f}", fontsize=7, va="center", ha="right")
    ax.axhline(0.5, c="k", lw=0.6, ls=":")
    ax.set_xticks(x); ax.set_xticklabels([r[0] for r in rows], fontsize=7); ax.set_ylim(0.2, 0.9)
    ax.set_ylabel("depth50 AUC (95 % CI), July 2025")
    near_key = f"within_{NEAR_M:g}m_of_legs"
    ax.set_title(f"Validation before (grey) / after (blue).\nFlooded ≥0.15 m: city {fb['domain']['km2']:.1f} → "
                 f"{fa['domain']['km2']:.1f} km², within {NEAR_M:g} m of legs {fb[near_key]['km2']:.1f} → "
                 f"{fa[near_key]['km2']:.1f} km²", fontsize=9)
    fig.suptitle(f"Gurugram, July 2025 storm (133 mm / 12 h): main drain legs as open channels with bank exchange "
                 f"(exploratory, A5)", fontsize=12, y=0.93)
    share = ROOT / "derived/share"
    share.mkdir(exist_ok=True)
    path = share / f"gurugram_legs_channel_{res['event']}.png"
    fig.savefig(path, dpi=170, bbox_inches="tight")
    print(path)


if __name__ == "__main__":
    main()
