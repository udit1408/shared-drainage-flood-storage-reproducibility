"""Where does the Gurugram drain network overflow, and do observed flood sites sit at the overflow points?

    python case/overflow_analysis.py gurugram_B_R1.5_133mm12h_G1-burnv2b-overflowmap          (needs scipy)
    python case/overflow_analysis.py --plot gurugram_B_R1.5_133mm12h_G1-burnv2b-overflowmap   (needs matplotlib)

Needs a run with drains stage1 that saved drain_nodes.npz (cumulative overflow returned at each node's rim).
1. Overflow totals, concentration (share from the top 1 % / 10 % of nodes) and split by outfall leg (each node is
   assigned to the first outfall reached downstream along the link directions).
2. City scale: share of flooded road / built-up area (max depth >= 0.15 m) within 100 m of an overflowing node
   (> 100 m3), against the share of all road / built-up area there.
3. Sites: overflow volume within 100 m of each site (news v4 primary for the run's storm, MCG 152, pump stations)
   against random built-up / road points (same seed and sampling as case/score_validation.py); AUC with bootstrap CI.
   Exploratory, post hoc (not pre-registered).
Writes derived/overflow_<run>.json and derived/share/gurugram_drain_overflow_<event>.png.
"""

from __future__ import annotations

import json
import sys
from collections import deque
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "derived/floodastra_runs"
LEG_NAMES = {419: "Leg 1", 307: "Leg 2", 202: "Leg 3 (Badshahpur)", 486: "Leg 4"}   # production node -> leg
R_SITE, R_AREA, OVERFLOW_MIN_M3, WET_M = 100.0, 100.0, 100.0, 0.15


def nearest_outfall(net: dict, outfalls: np.ndarray) -> np.ndarray:
    """Outfall each node drains to, approximated as the outfall fewest links away along the (undirected) network
    (link from/to is a definition order, not the flow direction); -1 for nodes not connected to any outfall."""
    n = net["node_x_m"].size
    nb = [[] for _ in range(n)]
    for f, t in zip(net["link_from"], net["link_to"]):
        nb[f].append(t); nb[t].append(f)
    owner = np.full(n, -1, np.int64)
    q = deque(int(o) for o in outfalls)
    for o in q:
        owner[o] = o
    while q:
        v = q.popleft()
        for u in nb[v]:
            if owner[u] < 0:
                owner[u] = owner[v]
                q.append(u)
    return owner


def main(folder: str) -> None:
    from scipy.spatial import cKDTree

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import score_validation as sv

    event_storm = {v: k for k, v in sv.STORMS.items()}
    run = RUNS / folder
    summ = json.loads((run / "summary.json").read_text())
    dn = np.load(run / "drain_nodes.npz")
    ov = dn["node_overflow_m3"]
    net = dict(np.load(ROOT / "derived/drains/storm_trunk_network.npz"))
    nxy = np.column_stack([net["node_x_m"], net["node_y_m"]])
    led = summ["ledger_m3"]

    em = np.load(run / "element_map.npy")
    cls = np.load(run / "classes.npy")
    area = np.load(run / "cell_area.npy")
    depth = np.load(run / "max_depth.npz")["max_depth"].astype(np.float64)
    cent = np.load(ROOT / "inputs/mesh/citywide_anuga_mesh_arrays.npz")["centroids_world"][np.flatnonzero(em >= 0)]
    tree = cKDTree(cent)

    # 1. totals, concentration, legs
    order = np.sort(ov)[::-1]
    tot = float(ov.sum())
    owner = nearest_outfall(net, dn["outfall_nodes"])
    legs = {}
    for o in np.unique(owner):
        m = owner == o
        key = LEG_NAMES.get(int(net["production_node_index"][o]), f"outfall_node_{int(o)}") if o >= 0 else "not_connected"
        legs[key] = {"nodes": int(m.sum()), "overflow_m3": float(ov[m].sum()), "share": float(ov[m].sum() / max(tot, 1e-9))}
    legs = dict(sorted(legs.items(), key=lambda kv: -kv[1]["overflow_m3"]))
    over = ov > OVERFLOW_MIN_M3
    res = {"run": folder, "event": summ["event"], "ledger_M_m3": {k: round(led[k] / 1e6, 3) for k in (
        "rain_m3", "drain_capture_m3", "drain_return_m3", "drain_outfall_m3", "boundary_net_m3", "surface_volume_m3")},
        "node_overflow_total_M_m3": round(tot / 1e6, 3),
        "outfall_volume_M_m3": {LEG_NAMES.get(int(net["production_node_index"][o]), f"node_{int(o)}"): round(float(v) / 1e6, 3)
                                for o, v in zip(dn["outfall_nodes"], dn["outfall_volume_m3"])},
        "nodes": int(ov.size), "nodes_overflowing_gt_100m3": int(over.sum()),
        "share_from_top1pct_nodes": float(order[: max(1, ov.size // 100)].sum() / tot),
        "share_from_top10pct_nodes": float(order[: max(1, ov.size // 10)].sum() / tot),
        "by_outfall_top10": dict(list(legs.items())[:10])}

    # 2. flooded area near overflow points
    otree = cKDTree(nxy[over])
    near = otree.query(cent, distance_upper_bound=R_AREA)[0] < R_AREA
    for name, k in (("road", 6), ("builtup", 2)):
        m = cls == k
        wet = m & (depth >= WET_M)
        res[f"{name}_flooded_area_share_within_100m_of_overflow"] = float(area[wet & near].sum() / area[wet].sum())
        res[f"{name}_all_area_share_within_100m_of_overflow"] = float(area[m & near].sum() / area[m].sum())

    # 3. sites vs random points
    ntree = cKDTree(nxy)

    def ov_near(xy):
        return np.array([ov[ntree.query_ball_point(p, R_SITE)].sum() for p in xy])

    rng = np.random.default_rng(sv.SEED)
    rand = {}
    for name, k in (("builtup", 2), ("road", 6)):
        pool = cent[cls == k]
        rand[name] = pool[rng.integers(0, len(pool), sv.N_RAND)] + rng.uniform(-10, 10, (sv.N_RAND, 2))
    rs = {k: ov_near(v) for k, v in rand.items()}
    sets = {"MCG_152": sv.mcg_set(tree)[0], "pumps_primary": sv.pump_set(tree, "primary")[0]}
    storm = event_storm.get(summ["event"])
    if storm:
        rep, _ = sv.news_set(storm, "v4", tree)
        sets[f"news_v4_{storm}"] = rep[["x", "y"]].to_numpy()
    brng = np.random.default_rng(sv.SEED + 1)
    res["sites"] = {}
    for name, xy in sets.items():
        s = ov_near(xy)
        res["sites"][name] = {"n": int(len(xy)), "median_overflow_within_100m_m3": float(np.median(s)),
                              "share_with_overflow_within_100m": float(np.mean(s > OVERFLOW_MIN_M3)),
                              **{f"random_{k}_share_with_overflow": float(np.mean(v > OVERFLOW_MIN_M3)) for k, v in rs.items()},
                              **{f"auc_vs_{k}": sv.auc(s, v) for k, v in rs.items()},
                              **{f"auc_vs_{k}_ci95": sv.auc_ci(s, v, brng) for k, v in rs.items()}}
    out = ROOT / f"derived/overflow_{folder}.json"
    out.write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))

    np.savez_compressed(ROOT / f"derived/overflow_{folder}_plot.npz", cent_wet=cent[depth >= WET_M], nxy=nxy, ov=ov,
                        outfall=dn["outfall_nodes"],
                        **{f"site_{k}": v for k, v in sets.items()})


def plot(folder: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    led = json.loads((RUNS / folder / "summary.json").read_text())["ledger_m3"]
    event = json.loads((RUNS / folder / "summary.json").read_text())["event"]
    d = np.load(ROOT / f"derived/overflow_{folder}_plot.npz")
    ov, nxy = d["ov"], d["nxy"]
    fig, ax = plt.subplots(figsize=(9, 9))
    ax.scatter(*d["cent_wet"].T, s=0.05, c="#9ecae1", lw=0, rasterized=True, label=f"max depth ≥ {WET_M} m")
    o = np.argsort(ov)
    sz = 2 + 60 * np.sqrt(ov[o] / ov.max())
    ax.scatter(nxy[o, 0], nxy[o, 1], s=np.where(ov[o] > OVERFLOW_MIN_M3, sz, 0), c="#d7301f", alpha=0.6, lw=0,
               label="drain overflow (size ∝ √volume)")
    ax.scatter(*d["site_MCG_152"].T, s=12, marker="^", facecolor="none", edgecolor="k", lw=0.7, label="MCG hotspots")
    for k in d.files:
        if k.startswith("site_news"):
            ax.scatter(*d[k].T, s=18, marker="o", facecolor="none", edgecolor="#6a3d9a", lw=0.9, label="news reports (v4)")
    ax.scatter(nxy[d["outfall"], 0], nxy[d["outfall"], 1], s=40, marker="s", c="k", label="leg outfalls")
    ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
    ax.set_title(f"Gurugram, {event}: drains return {led['drain_return_m3']/1e6:.1f} of "
                 f"{led['drain_capture_m3']/1e6:.1f} M m³ captured; only {led['drain_outfall_m3']/1e6:.1f} M m³ leaves", fontsize=10)
    ax.legend(loc="lower left", fontsize=8, markerscale=1.5)
    share = ROOT / "derived/share"
    share.mkdir(exist_ok=True)
    fig.savefig(share / f"gurugram_drain_overflow_{event}.png", dpi=200, bbox_inches="tight")

if __name__ == "__main__":
    plot(sys.argv[2]) if sys.argv[1] == "--plot" else main(sys.argv[1])
