"""X-ROT scoring (DECLARATION.md s5-s6, PREDICTIONS_SEALED_20261107.md P1-P8, lock A6 H4 rule, A19 noise rule, A25 host rule).
Scored host: GPU host C (all 9 runs). Run in irs_global/derived/rotterdam/ on GPU host C:  python xrot_score.py
Per run: person-hours E (hourly snapshots x people) above 0.05/0.15/0.30 m per declared sub-area; flooded area
(peak >= 0.15 m); peak and mean of max depth; boezem (-0.43 group) peak level and hours above -0.2 m NAP; pumped volume
per class (MAIN = Schilthuis + Abraham Kroes; polder = the rest); mass residual.
Sub-areas (zones_xrot / zone_lines_xrot, fixed before any run): A_local = storage + local (zone_armA 0|1, 97,466 tri);
A_ring = zone_armA 2; prins_alexander = CBS wijk WK059914; rest = domain minus A_local and A_ring; boezem = level group 0
cells; domain. Primary E counts every cell as declared; E_land (water class excluded) is a sensitivity only.
Noise (A19): per scored quantity |0R-out - 0-out|; there is no on-repeat, so the out band is applied to both conditions.
A prediction is 'unclear' when its deciding effect is within that noise. H2 (spillover): A - 0 per CBS wijk."""
import json, numpy as np
R = lambda a: f"runs/rotterdam_B_R1.9_ev20110714_XROT-{a}-full_arc/"
RUNS = ["0-on", "0-out", "A-on", "A-out", "W-on", "W-out", "AB-on", "AB-out", "0R-out"]
c = np.load(R("0-on") + "cells.npz"); pix, ppl, area, cls = c["pixel"], c["people"].astype(float), c["cell_area"].astype(float), c["classes"]
zl = np.load("zone_lines_xrot.npz"); za, zw = zl["zone_armA"], zl["zone_wijk"]
boez = np.load("level_groups_xrot.npz")["group"] == 0
SUB = {"domain": np.ones(pix.size, bool), "A_local": (za == 0) | (za == 1), "A_ring": za == 2, "prins_alexander": zw == 83, "boezem": boez}
SUB["rest"] = ~(SUB["A_local"] | SUB["A_ring"])
land = cls != 1
THR = (0.05, 0.15, 0.30)
wj = json.load(open("zones_xrot.json"))["wijk"]

def metrics(a):
    p = R(a); s = json.load(open(p + "summary.json")); assert s["completed"] and s["simulated_s"] == 172800.0, a
    assert np.array_equal(np.load(p + "cells.npz")["pixel"], pix)
    z = np.load(p + "snapshot_depth.npz"); keys = sorted(z.files, key=lambda k: int(k[1:])); assert len(keys) == 48
    E = {k: np.zeros(3) for k in SUB}; EL = {k: np.zeros(3) for k in SUB}; Ew = np.zeros(int(zw.max()) + 1)
    for key in keys:
        h = z[key].astype(float)
        for i, t in enumerate(THR):
            w = ppl * (h >= t)
            for k, m in SUB.items(): E[k][i] += w[m].sum(); EL[k][i] += w[m & land].sum()
            if i == 1: Ew += np.bincount(zw[zw >= 0], weights=w[zw >= 0], minlength=Ew.size)
    hm = np.load(p + "max_depth.npz")["max_depth"].astype(float)
    se = np.load(p + "series.npz"); lv = se["level_m"][:, 0]; names = [str(x) for x in se["pump_names"]]
    main = np.array([("Schilthuis" in n) or ("Kroes" in n) for n in names]); assert main.sum() == 2, [n for n in names if "Schilt" in n or "Kroes" in n]
    pv = se["pump_station_m3"][-1]
    L = s["ledger_m3"]
    return {"E": {k: v.tolist() for k, v in E.items()}, "E_land": {k: v.tolist() for k, v in EL.items()}, "E_wijk_015": Ew.tolist(),
            "flooded_km2": {k: float(area[m & (hm >= 0.15)].sum() / 1e6) for k, m in SUB.items()},
            "flooded_land_km2": {k: float(area[m & land & (hm >= 0.15)].sum() / 1e6) for k, m in SUB.items()},
            "peak_depth_m": {k: float(hm[m].max()) for k, m in SUB.items()}, "mean_maxdepth_m": {k: float(hm[m].mean()) for k, m in SUB.items()},
            "boezem_peak_m_NAP": float(np.nanmax(lv)), "boezem_h_above_m020": float((lv > -0.2).sum() * 0.25),
            "pumped_main_m3": float(pv[main].sum()), "pumped_polder_m3": float(pv[~main].sum()), "pumped_out_ledger_m3": L["pumped_out_m3"],
            "mass_residual_m3": L["mass_residual_m3"], "mass_residual_rel_inputs": L["mass_residual_m3"] / (L["rain_m3"] + L["initial_volume_m3"]),
            "steps": s["steps"], "snapshots": len(keys)}

M = {a: metrics(a) for a in RUNS}
e = lambda a, k, i=1: M[a]["E"][k][i]
noise = {k: abs(e("0R-out", k) - e("0-out", k)) for k in SUB}
noise_I = {k: 2 * noise[k] for k in SUB}             # 4-run combination: two differences' noise, as X-HOU
noise["boezem_peak_m"] = abs(M["0R-out"]["boezem_peak_m_NAP"] - M["0-out"]["boezem_peak_m_NAP"])
cmp = {}
for c_ in ("on", "out"):
    for a in ("A", "W", "AB"):
        cmp[f"{a}_minus_0_{c_}"] = {k: e(f"{a}-{c_}", k) - e(f"0-{c_}", k) for k in SUB}
    cmp[f"I_{c_}"] = {k: e(f"AB-{c_}", k) - e(f"A-{c_}", k) - e(f"W-{c_}", k) + e(f"0-{c_}", k) for k in SUB}
cmp["out_minus_on_0"] = {k: e("0-out", k) - e("0-on", k) for k in SUB}
cmp["H1_L"] = {k: (1 - cmp["A_minus_0_out"][k] / cmp["A_minus_0_on"][k]) if cmp["A_minus_0_on"][k] else None for k in SUB}
unc = lambda v, k, n=noise: abs(v) <= n[k]
d = lambda key, k="domain": cmp[key][k]
E0 = lambda c_: e(f"0-{c_}", "domain")
P = {}
P["P1"] = {"peak_on": M["0-on"]["boezem_peak_m_NAP"], "peak_out": M["0-out"]["boezem_peak_m_NAP"],
           "rise_m": M["0-out"]["boezem_peak_m_NAP"] - M["0-on"]["boezem_peak_m_NAP"], "noise_m": noise["boezem_peak_m"]}
P["P1"]["result"] = "right" if P["P1"]["rise_m"] >= 0.20 else "wrong"
v = d("out_minus_on_0"); P["P2"] = {"value": v, "rel": v / E0("on"), "noise": noise["domain"], "result": "unclear" if unc(v, "domain") else ("right" if v > 0 else "wrong")}
P["P3"] = {c_: {"value": d(f"W_minus_0_{c_}"), "rel": d(f"W_minus_0_{c_}") / E0(c_)} for c_ in ("on", "out")}
P["P3"]["noise"] = noise["domain"]
P["P3"]["result"] = "unclear" if any(unc(P["P3"][c_]["value"], "domain") for c_ in ("on", "out")) else ("right" if all(P["P3"][c_]["value"] <= 0 for c_ in ("on", "out")) else "wrong")
P["P4"] = {"abs_on": abs(d("W_minus_0_on")), "abs_out": abs(d("W_minus_0_out")), "noise": noise["domain"]}
P["P4"]["result"] = "unclear" if abs(P["P4"]["abs_out"] - P["P4"]["abs_on"]) <= noise["domain"] else ("right" if P["P4"]["abs_out"] > P["P4"]["abs_on"] else "wrong")
P["P5"] = {c_: {"value": d(f"A_minus_0_{c_}"), "rel": d(f"A_minus_0_{c_}") / E0(c_)} for c_ in ("on", "out")}
P["P5"]["result"] = "right" if all(abs(P["P5"][c_]["rel"]) < 0.01 for c_ in ("on", "out")) else "wrong"
v = d("A_minus_0_on", "A_local"); P["P6"] = {"value": v, "noise": noise["A_local"], "result": "unclear" if unc(v, "A_local") else ("right" if v < 0 else "wrong")}
Lv = cmp["H1_L"]["A_local"]
P["P7"] = {"L": Lv, "A0_on": d("A_minus_0_on", "A_local"), "A0_out": d("A_minus_0_out", "A_local"), "noise": noise["A_local"],
           "result": "unclear" if (unc(d("A_minus_0_on", "A_local"), "A_local") or Lv is None) else ("right" if Lv > 0 else "wrong")}
P["P8"] = {c_: {"value": d(f"I_{c_}"), "rel": d(f"I_{c_}") / E0(c_)} for c_ in ("on", "out")}
P["P8"]["result"] = "right" if all(abs(P["P8"][c_]["rel"]) < 0.005 for c_ in ("on", "out")) else "wrong"
# H2: A - 0 per wijk at 0.15 m
Ew = {a: np.array(M[a]["E_wijk_015"]) for a in RUNS}
H2 = {}
for c_ in ("on", "out"):
    dw = Ew[f"A-{c_}"] - Ew[f"0-{c_}"]; o = np.argsort(dw)
    H2[c_] = {"sum_increases": float(dw[dw > 0].sum()), "sum_decreases": float(dw[dw < 0].sum()),
              "largest_decrease": [(wj[str(i)][1], float(dw[i])) for i in o[:3]], "largest_increase": [(wj[str(i)][1], float(dw[i])) for i in o[::-1][:3]],
              "outside_A_local_ring": cmp[f"A_minus_0_{c_}"]["rest"], "A_local": cmp[f"A_minus_0_{c_}"]["A_local"], "A_ring": cmp[f"A_minus_0_{c_}"]["A_ring"]}
out = {"host": "gpu-host-c", "population_domain": float(ppl.sum()), "people_on_water_cells": float(ppl[~land].sum()),
       "noise_015": noise, "noise_I_015": noise_I, "runs": M, "comparisons": cmp, "predictions": P, "H2_wijk": H2,
       "H4": {"X_sealed": "H4_X_seal_rotterdam_20261108/X_SEALED_ROTTERDAM.md", "L_A_local": Lv}}
json.dump(out, open("xrot_scores.json", "w"), indent=1, default=float)
print(json.dumps({k: v for k, v in out.items() if k != "runs"}, indent=1, default=float))
for a in RUNS:
    m = M[a]; print(a, "E.15 dom", round(e(a, "domain")), "Aloc", round(e(a, "A_local")), "land dom", round(m["E_land"]["domain"][1]),
                    "boezem pk", round(m["boezem_peak_m_NAP"], 3), "h>-0.2", m["boezem_h_above_m020"], "main", round(m["pumped_main_m3"]), "polder", round(m["pumped_polder_m3"]), "res", round(m["mass_residual_m3"], 3))
