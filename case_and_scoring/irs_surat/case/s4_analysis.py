"""S4 connected wetland analysis (plan: notes/s4_connected_wetland_2026-10-25.md).

IRS indices of S2, S3, S4 and S4-eq against the matching B run at each storm level (primary: channel elements counted
as designated; strict: original classes), crossover storms, use of the dug space, drainage of the connected
depressions, and the E7 x0.5 flux-line pair. Writes derived/irs_R1.3_S4_connected.json.

Class maps (cold review 1, findings 2 and 9):
- primary  : pre-registered headline. S4 / S4-eq channel elements (union) count as designated, as coded on 25 Oct.
- primary_alldug : primary, plus every other element the works dig (bed lowered > 0.01 m against B in S3, S4 or
  S4-eq), e.g. S3's own lowering of 1.35 km2 of crop/vegetated/bare edge cells. This treats S3's digging the same way
  as the S4 channels (and is the literal reading of the plan's "bed lowered > 0.01 m outside W").
- strict   : original classes; water standing in any dug cell outside class 0 counts as burden.
"Volume" = sum over elements of area x max depth (envelope of per-element maxima, not a simultaneous volume);
keys ending _mm3 are million m3.

    python s4_analysis.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

import connect_wetland as cw
import irs_on_mesh as im
import runset
import surat_case as sc
from floodastra.io.mike_mesh import read_mike_mesh

RUNS = sc.LAB / "irs_surat/derived/floodastra_runs"
LEVELS = [0.0, 0.1, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0]    # x0.0 = tide only (no rain)
EXISTING = {0.25: "R1.2_E5-rain0.25x_dgx2", 0.5: "dev-a58b342_E5_r05_dgx", 0.75: "R1.2_E5-rain0.75x", 1.0: "dev-a58b342", 1.5: "dev-a58b342_E5_r15",
            2.0: "R1.2_E5-rain2.0x_dgx2"}
S4EQ_DEPTH = 0.899


def folder(scen: str, r: float) -> Path:
    if runset.WARM:                                                    # warm-start reruns (IRS_RUNSET=warm)
        if scen in ("B", "S2", "S3"):
            return runset.warm_folder(RUNS, f"surat_{scen}_R1.2_E5-rain{r}x")
        tag = {"S4": "S4-connected", "S4eq": "S4eq-connected"}[scen]
        return runset.warm_folder(RUNS, f"surat_S3_R1.3_{tag}_E5-rain{r}x")
    if scen == "B" and r == 0.25:                                      # B x0.25 run on the Mac (cold review 1 queue)
        return RUNS / "surat_B_R1.2_E5-rain0.25x"
    if scen in ("B", "S2", "S3") and r in (0.0, 0.1):                  # small-storm end (tools/e5small_dispatch.sh)
        base = RUNS / f"surat_{scen}_R1.2_E5-rain{r}x"
        return next((p for p in (RUNS / f"{base.name}_{h}" for h in ("gpu-host-c", "gpu-host-a", "gpu-host-b", "mac")) if p.exists()),
                    RUNS / f"{base.name}_arc")
    if scen in ("B", "S2", "S3"):
        return RUNS / f"surat_{scen}_{EXISTING[r]}"
    tag = {"S4": "S4-connected", "S4eq": "S4eq-connected"}[scen]
    mac = RUNS / f"surat_S3_R1.3_{tag}_E5-rain{r}x"
    for p in (mac, *(RUNS / f"{mac.name}_{h}" for h in ("dgx2", "gpu-host-b", "gpu-host-c", "gpu-host-a", "mac"))):   # Mac, DGX 2 (= GPU host B, old suffix), GPU host B, GPU host C, GPU host A
        if p.exists():
            return p
    return RUNS / f"{mac.name}_dgx2"


def design_depth_mm() -> float:
    """Design-storm depth the model applies at x1.0: the 2026_rainfall series (mm/h), linear between hourly values,
    integrated over the run (0-14 h). = 324.75 mm (ledger: 165.86 M m3 over 510.74 km2)."""
    ts = sc._series("2D_design_storms", "2026_rainfall")
    t = np.linspace(0.0, sc.RUN_HOURS * 3600.0, 14 * 3600 + 1)
    return float(np.trapezoid(np.interp(t, ts.times_s, ts.values), t) / 3600.0)


CACHE = sc.LAB / "irs_surat/derived/s4_layers_cache.npz"


def layers_cached():
    """The arrays of layers() that the exposure / night-light tools need, cached (layers() takes ~80 s)."""
    if CACHE.exists():
        z = np.load(CACHE)
        return {k: z[k] for k in z.files}
    L = layers()
    out = {"ch_S4": L["S4"]["channels"], "ch_S4eq": L["S4eq"]["channels"], "dbed_S3": L["S3"]["dbed"],
           "dbed_S4": L["S4"]["dbed"], "dbed_S4eq": L["S4eq"]["dbed"], "W": L["W"]}
    np.savez_compressed(CACHE, **out)
    return out


def maxdepth(run: Path) -> np.ndarray:
    return np.load(run / "max_depth.npz")["max_depth"][np.load(run / "element_map.npy")]


def crossover(xs, ys):
    for (x0, y0), (x1, y1) in zip(zip(xs, ys), zip(xs[1:], ys[1:])):
        if y0 < 0 <= y1:
            return x0 + (x1 - x0) * (-y0) / (y1 - y0)
    return None if ys[0] < 0 else f"< {xs[0]}"


def layers():
    """Element bed lowering against the baseline terrain for S3, S4 and S4-eq, and the connected depressions."""
    mesh = read_mike_mesh(sc.S2DIR / "creek_model_redesign_Flooding/creek_model_redesign.mesh")
    base = read_mike_mesh(sc.BDIR / "creek_model_redesign_Flooding/creek_model_redesign.mesh")
    tri = mesh.triangles
    bed_b = base.node_z[tri].mean(axis=1)
    out = {"S3": {"dbed": bed_b - mesh.node_z[tri].mean(axis=1), "channels": np.zeros(len(tri), bool), "report": None}}
    for name, d in (("S4", 1.0), ("S4eq", S4EQ_DEPTH)):
        z0 = base.node_z + d * (mesh.node_z - base.node_z)
        z, rep, ch = sc.connection_layer(mesh, z0)
        out[name] = {"dbed": bed_b - z[tri].mean(axis=1), "dbed_wetland": bed_b - z0[tri].mean(axis=1),
                     "channels": ch, "report": rep}
    # connected-depression elements (same deterministic fill/spill as the layer, on the S3 terrain)
    w_nodes = (base.node_z - mesh.node_z) > 0.01
    W = w_nodes[tri].all(axis=1)
    import connect_wetland as cwm
    from floodastra.core.triangular_backend import _orient_triangles_ccw
    from floodastra.mesh.edges import build_edges

    oriented, _ = _orient_triangles_ccw(mesh.nodes_xy, tri)
    _, right, _, _, _, _, edge_nodes = build_edges(mesh.nodes_xy, oriented)
    bed = mesh.node_z[tri].mean(axis=1)
    _, bank, crest, _ = sc.build_coupling("S3", mesh, oriented, edge_nodes, right, None, bed, defer_nodes=True)
    tide = np.flatnonzero((mesh.node_code[tri] == 2).any(axis=1))
    indptr, nbr = cwm.element_adjacency(mesh.nodes_xy, tri)
    seeds = np.concatenate([np.flatnonzero(W), bank, tide])
    fill, _ = cwm.priority_flood(bed, indptr, nbr, seeds, np.concatenate([bed[W], np.maximum(crest, bed[bank]), bed[tide]]),
                                 np.concatenate([np.full(W.sum(), 1), np.full(len(bank), 2), np.full(len(tide), 3)]))
    mask = np.zeros(len(tri), bool)
    mask[seeds] = True
    comp, _ = cwm.depressions(bed, fill, mask, indptr, nbr, None)
    ids = [c["depression"] for c in out["S4"]["report"]["channels"]]
    out["dep_cells"] = np.isin(comp, ids)
    out["dep_store"] = np.maximum(fill - bed, 0.0)
    out["W"] = W
    return out


def main() -> None:
    classes, area = im.element_classes_and_area()
    ref = np.load(sc.EXP / "replication_index/element_classes.npy")
    assert np.array_equal(ref.astype(int), classes.astype(int)), "class maps differ"
    L = layers()
    union = L["S4"]["channels"] | L["S4eq"]["channels"]
    alldug = union | (L["S3"]["dbed"] > 0.01) | (L["S4"]["dbed"] > 0.01) | (L["S4eq"]["dbed"] > 0.01)
    cls_primary = np.where(union & (classes >= 0), 0, classes)
    cls_alldug = np.where(alldug & (classes >= 0), 0, classes)
    maps = (("primary", cls_primary), ("primary_alldug", cls_alldug), ("strict", classes))
    design_mm = design_depth_mm()
    s3dug = L["S3"]["dbed"] > 0.01
    footprint = {
        "S3_dug_by_class": {str(k): {"elements": int((s3dug & (classes == k)).sum()),
                                     "area_km2": float(area[s3dug & (classes == k)].sum() / 1e6),
                                     "dug_mm3": float((area * L["S3"]["dbed"])[s3dug & (classes == k)].sum() / 1e6)}
                            for k in range(-1, 6)},
        "channel_union_by_class": {str(k): {"elements": int((union & (classes == k)).sum()),
                                            "area_km2": float(area[union & (classes == k)].sum() / 1e6)}
                                   for k in range(-1, 6)},
        "channels_S4_elements": int(L["S4"]["channels"].sum()), "channels_S4eq_elements": int(L["S4eq"]["channels"].sum()),
        "channels_S4_count": L["S4"]["report"]["connected"], "channels_S4eq_count": L["S4eq"]["report"]["connected"],
        "channels_shared_elements": int((L["S4"]["channels"] & L["S4eq"]["channels"]).sum()),
        "alldug_in_domain_elements": int((alldug & (classes >= 0)).sum()),
        "wetland_W_dug_mm3": {s: float((area * np.maximum(L[s]["dbed"], 0))[L["W"]].sum() / 1e6) for s in ("S3", "S4", "S4eq")},
        "outside_W_dug_mm3": {s: float((area * np.maximum(L[s]["dbed"], 0))[~L["W"]].sum() / 1e6) for s in ("S3", "S4", "S4eq")},
    }
    res = {"plan": "notes/s4_connected_wetland_2026-10-25.md", "levels": LEVELS, "s4eq_depth_m": S4EQ_DEPTH,
           "channel_union_elements": int(union.sum()),
           "channel_union_in_domain_km2": float(area[union & (classes >= 0)].sum() / 1e6),
           "design_depth_mm": design_mm, "footprint": footprint,
           "irs": {k: {} for k, _ in maps}, "crossover": {}, "decomposition": {}, "use": {}, "depressions": {},
           "missing": []}
    for r in LEVELS:
        runs = {s: folder(s, r) for s in ("B", "S2", "S3", "S4", "S4eq")}
        have = {s: p for s, p in runs.items() if (p / "max_depth.npz").exists()}
        res["missing"] += [str(p.name) for s, p in runs.items() if s not in have]
        if "B" not in have:
            continue
        mx = {s: maxdepth(p) for s, p in have.items()}
        for label, cl in maps:
            res["irs"][label][str(r)] = im.irs(mx, cl, area)
        for s in [x for x in ("S3", "S4", "S4eq") if x in mx]:
            dbed = L[s]["dbed"]
            dug = dbed > 0.01
            used = area * np.minimum(mx[s], np.maximum(dbed, 0))
            parts = {"all": dug, "wetland": dug & L["W"], "channels": dug & L[s]["channels"]}
            res["use"].setdefault(s, {})[str(r)] = {
                k: {"dug_m3": float((area * dbed)[m].sum()), "water_m3": float(used[m].sum()),
                    "fraction": float(used[m].sum() / max((area * dbed)[m].sum(), 1.0))} for k, m in parts.items()}
            if "B" not in mx:
                continue
            dc = L["dep_cells"]
            res["depressions"].setdefault(s, {})[str(r)] = {
                "depression_storage_m3": float((area * L["dep_store"])[dc].sum()),
                "B_water_m3": float((area * mx["B"])[dc].sum()), "water_m3": float((area * mx[s])[dc].sum()),
                "S3_water_m3": float((area * mx["S3"])[dc].sum()) if "S3" in mx else None}
    for label, _ in maps:
        res["crossover"][label] = {}
        for s in ("S2", "S3", "S4", "S4eq"):
            pts = [(r, res["irs"][label][str(r)][s]["net_nondesignated_relief_volume_mm3"])
                   for r in LEVELS if str(r) in res["irs"][label] and s in res["irs"][label][str(r)]]
            if pts:
                x = crossover(*zip(*pts))
                res["crossover"][label][s] = {"points": pts, "crossover_rain_scale": x,
                                              "crossover_depth_mm": x * design_mm if isinstance(x, float) else x}
        dec = {}
        for r in LEVELS:
            v = res["irs"][label].get(str(r), {})
            if all(k in v for k in ("S3", "S4", "S4eq")):
                g = {k: v[k]["net_nondesignated_relief_volume_mm3"] for k in ("S3", "S4", "S4eq")}
                dec[str(r)] = {"connection_S3_to_S4eq": g["S4eq"] - g["S3"], "storage_S4eq_to_S4": g["S4"] - g["S4eq"],
                               "total_S3_to_S4": g["S4"] - g["S3"],
                               "connection_share": (g["S4eq"] - g["S3"]) / (g["S4"] - g["S3"]) if g["S4"] != g["S3"] else None}
        res["decomposition"][label] = dec
    e7 = {}
    for name, f in (("S4", "surat_S3_R1.3_S4-connected_E5-rain0.5x_E7-full_dgx2"),
                    ("S3", "surat_S3_R1.3_E5-rain0.5x_E7-full_dgx2")):
        p = RUNS / f / "control_sections.json"
        if p.exists():
            ln = json.loads(p.read_text())["lines"]
            e7[name] = {"all_to_wetland_m3": ln["all_to_wetland"]["net_m3"],
                        "nondesignated_to_wetland_m3": -ln["wetland_to_nondesignated"]["net_m3"],
                        "builtup_to_wetland_m3": ln["builtup_to_wetland"]["net_m3"],
                        "all_to_nondesignated_m3": ln["all_to_nondesignated"]["net_m3"]}
    res["e7_rain0.5x"] = e7
    out = runset.out(sc.LAB / "irs_surat/derived/irs_R1.3_S4_connected.json")
    out.write_text(json.dumps(res, indent=1))
    for label, _ in maps:
        print(label)
        for s, v in res["crossover"][label].items():
            print(f"  {s:5s}", " ".join(f"{r}:{y:+.2f}" for r, y in v["points"]), " crossover", v["crossover_rain_scale"])
    print("missing", res["missing"])
    print("design depth mm", round(design_mm, 2))
    print(json.dumps({"decomposition": res["decomposition"], "footprint": footprint}, indent=1))


if __name__ == "__main__":
    main()
