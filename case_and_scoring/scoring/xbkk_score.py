"""X-BKK scoring (lock A36; declaration DECLARATION_SEALED_20261109.md, sha256 c77c2c85...). Run on GPU host C from
irs_global/derived/bangkok_dd/ (CPU cores 112-127). E = person-hours at >= 0.15 m from the 72 hourly snapshots x cells.npz people.
Noise band: |E(0R-out) - E(0-out)| per sub-area, applied to both conditions (declared). Unclear = |effect| <= noise.
Sub-areas: domain; arm-A local area (arm_A_local.npy, pond + 500 m); S-drained khwaeng = khwaeng whose cells are mostly
assigned to the S outlets by the case's own drained-area rule (priority_assign over the run bed from the outlet seeds, as
prepare_bangkok_dd.py lines 261-264; the label array was not saved by the build, so it is recomputed here).
Inherited exposure (A33 rule, khwaeng, 0-out): f = max(imp,0) / (rain_k + max(imp,0)), rain_k = ledger rain depth x khwaeng area;
net import from control_sections lines 'khwaengI_to_khwaegJ' (net_m3 > 0 = I -> J). Storage-cell sensitivity (A33 rule):
people in cells whose bed A lowers by > 0.10 m are removed in every arm."""
import json, sys, hashlib, numpy as np
sys.path.insert(0, "../../case")
from prepare_bangkok_dd import priority_assign
A2 = "--a2" in sys.argv     # lock A38: corrected arm A (added storage starts empty); arm-A runs read from XBKK-A2-*
ALIAS = {"A-on": "A2-on", "A-out": "A2-out"} if A2 else {}
class _Runs:
    def format(self, r): return "runs/bangkok_dd_B_R1.9_ev20260924dd_XBKK-{}-full_arc/".format(ALIAS.get(r, r))
R = _Runs()
RUNS = ["0-on", "0-out", "A-on", "A-out", "0R-out"]
c0 = np.load(R.format("0-on") + "cells.npz"); pix, ppl, area, bed0 = c0["pixel"], c0["people"].astype(float), c0["cell_area"].astype(float), c0["bed"].astype(float)
cA = np.load(R.format("A-on") + "cells.npz"); bedA = cA["bed"].astype(float); assert np.array_equal(cA["pixel"], pix)
st = np.load("static.npz"); g = json.loads(str(st["grid"])); ny, nx = st["domain"].shape
loc = np.load("arm_A_local.npy").ravel()[pix].astype(bool)
z = np.load("zone_lines_xbkk.npz"); kw = z["zone_khwaeng"]; names = json.load(open("zones_xbkk.json"))["khwaeng"]
water = (st["channel"] | st["urban_channel"] | st["bwater"] | (st["pond"] > 0)).ravel()[pix]
# drained-area labels (recomputed): pixel bed from cells (two triangles per pixel share the pixel)
bed_pix = np.full(ny * nx, np.nan); bed_pix[pix] = bed0; bed_pix = bed_pix.reshape(ny, nx)
dom = st["domain"].astype(bool) & np.isfinite(bed_pix)
lab, _, _ = priority_assign(np.where(dom, bed_pix, 1e3), dom, np.where(st["outlet"] > 0, st["outlet"], 0))
lab_c = lab.ravel()[pix]
drained_km2 = [float(area[lab_c == i].sum() / 1e6) for i in range(1, 5)]
S_share_k = {k: float(area[(kw == k) & (lab_c == 1)].sum() / area[kw == k].sum()) for k in range(14)}
S_kh = [k for k, v in S_share_k.items() if v > 0.5]
Smask = np.isin(kw, S_kh)
store = (bedA - bed0) < -0.10
SUB = {"domain": np.ones(pix.size, bool), "local": loc, "S_khwaeng": Smask, "local_xstore": loc & ~store, "domain_xstore": ~store}
M, peak = {}, {}
for r in RUNS:
    p = R.format(r); s = json.load(open(p + "summary.json")); assert s["completed"], r
    zz = np.load(p + "snapshot_depth.npz"); keys = sorted(zz.files, key=lambda k: int(k[1:]))
    E = {k: 0.0 for k in SUB}; Ek = np.zeros(14); hourly = []
    for key in keys:
        w = ppl * (zz[key].astype(float) >= 0.15)
        for k, m in SUB.items(): E[k] += float(w[m].sum())
        Ek += np.bincount(kw, weights=w, minlength=14); hourly.append(float(w.sum()))
    se = np.load(p + "series.npz"); ln = [str(x) for x in se["level_names"]]; iS = ln.index("outlets S (Saen Saep)")
    M[r] = {"E": E, "E_khwaeng": Ek.tolist(), "snapshots": len(keys), "peak_exposed_people": max(hourly), "peak_hour": int(np.argmax(hourly)) + 1,
            "hourly_exposed": hourly, "S_level_peak_m": float(se["level_m"][:, iS].max()), "S_level_peak_t_h": float(se["t_s"][int(np.argmax(se["level_m"][:, iS]))] / 3600),
            "pumped_m3": s["ledger_m3"]["pumped_out_m3"], "rain_m3": s["ledger_m3"]["rain_m3"], "mass_residual_m3": s["ledger_m3"]["mass_residual_m3"],
            "rel_inputs": s["ledger_m3"]["mass_residual_rel_to_inputs"],
            "initial_volume_m3": s["ledger_m3"].get("initial_volume_m3"), "argv_init": [a for a in s["argv"] if a.endswith(".npy") and "init_level" in a],
            "mak_level_init_m": float(se["level_m"][0, ln.index("Bueng Makkasan")]), "mak_level_peak_m": float(se["level_m"][:, ln.index("Bueng Makkasan")].max()), "wall_min": round(s["wall_s"] / 60),
            "max_depth_sha256": hashlib.sha256(open(p + "max_depth.npz", "rb").read()).hexdigest()}
e = lambda r, k="domain": M[r]["E"][k]
noise = {k: abs(e("0R-out", k) - e("0-out", k)) for k in SUB}
def v(right, eff, nz): return "unclear" if abs(eff) <= nz else ("right" if right else "wrong")
P = {}
d = e("0-out") - e("0-on"); dS = e("0-out", "S_khwaeng") - e("0-on", "S_khwaeng")
P["B2"] = {"rel_increase": d / e("0-on"), "S_khwaeng_share": dS / d if d else None, "S_khwaeng": [names[str(k)] for k in S_kh],
           "verdict": v(d / e("0-on") > 0.05 and (dS / d if d else 0) > 0.5, d, noise["domain"])}
for tag, loc_k, dom_k in (("sealed", "local", "domain"), ("storage_cells_excluded", "local_xstore", "domain_xstore")):
    a_on = e("A-on", loc_k) - e("0-on", loc_k); a_out = e("A-out", loc_k) - e("0-out", loc_k)
    L = 1 - a_out / a_on if a_on else None
    P[f"B3_{tag}"] = {"A_minus_0_local_on": a_on, "A_minus_0_local_out": a_out, "L": L, "noise_local": noise[loc_k],
                      "a_verdict": v(a_on < 0, a_on, noise[loc_k]),
                      "b_verdict": "unclear" if (L is None or abs(a_on) <= noise[loc_k]) else ("right" if L > 0 else "wrong")}
    P[f"B4_{tag}"] = {c: {"A_minus_0_domain": e(f"A-{c}", dom_k) - e(f"0-{c}", dom_k), "rel": (e(f"A-{c}", dom_k) - e(f"0-{c}", dom_k)) / e(f"0-{c}", dom_k),
                          "right": abs(e(f"A-{c}", dom_k) - e(f"0-{c}", dom_k)) < 0.02 * e(f"0-{c}", dom_k)} for c in ("on", "out")}
P["T1"] = {"peak_exposed_people_0on": M["0-on"]["peak_exposed_people"], "domain_people": float(ppl.sum()),
           "share": M["0-on"]["peak_exposed_people"] / ppl.sum(), "right": M["0-on"]["peak_exposed_people"] / ppl.sum() > 0.10}
P["T2"] = {"S_peak_on_m": M["0-on"]["S_level_peak_m"], "S_peak_out_m": M["0-out"]["S_level_peak_m"],
           "t_on_h": M["0-on"]["S_level_peak_t_h"], "t_out_h": M["0-out"]["S_level_peak_t_h"],
           "right": M["0-out"]["S_level_peak_m"] > M["0-on"]["S_level_peak_m"] or M["0-out"]["S_level_peak_t_h"] < M["0-on"]["S_level_peak_t_h"]}
# inherited exposure, 0-out
L_ = json.load(open(R.format("0-out") + "control_sections.json"))["lines"]
imp = np.zeros(14)
for k, val in L_.items():
    if k.startswith("khwaeng") and "_to_khwaeng" in k:
        i, j = (int(x.replace("khwaeng", "")) for x in k.split("_to_")); n = val["net_m3"]; imp[j] += n; imp[i] -= n
rain_depth = M["0-out"]["rain_m3"] / area.sum()
Ak = np.bincount(kw, weights=area, minlength=14); rain_k = rain_depth * Ak
f = np.maximum(imp, 0) / (rain_k + np.maximum(imp, 0)); Ek = np.array(M["0-out"]["E_khwaeng"]); inh = f * Ek
top3 = np.sort(inh)[::-1][:3].sum() / inh.sum() if inh.sum() else None
P["IB1"] = {"inherited_share": float(inh.sum() / Ek.sum()), "right": inh.sum() / Ek.sum() >= 0.10}
P["IB2"] = {"top3_share": float(top3) if top3 is not None else None, "right": top3 is not None and top3 >= 0.60,
            "top": [[names[str(int(k))], round(float(inh[k])), round(float(f[k]), 3), round(float(imp[k] / Ak[k] * 1000), 1)] for k in np.argsort(-inh)[:5]]}
out = {"rule": __doc__.splitlines()[0], "drained_km2_recomputed": drained_km2, "drained_km2_build": [30.1257, 1.5516, 6.9993, 4.1409],
       "S_share_by_khwaeng": {names[str(k)]: round(v_, 3) for k, v_ in S_share_k.items()},
       "storage_cells": {"n": int(store.sum()), "people": float(ppl[store].sum())},
       "sub_area_km2_people": {k: [float(area[m].sum() / 1e6), float(ppl[m].sum())] for k, m in SUB.items()},
       "noise": noise, "runs": {r: {k: v_ for k, v_ in M[r].items() if k != "hourly_exposed"} for r in RUNS},
       "hourly_exposed": {r: M[r]["hourly_exposed"] for r in RUNS},
       "khwaeng_import_m3": imp.tolist(), "khwaeng_import_mm": (imp / Ak * 1000).tolist(), "khwaeng_inherited_ph": inh.tolist(),
       "predictions": P}
json.dump(out, open("xbkk_scores_A2.json" if A2 else "xbkk_scores.json", "w"), indent=1, default=float)
print(json.dumps({k: out[k] for k in ("drained_km2_recomputed", "S_share_by_khwaeng", "storage_cells", "noise", "predictions")}, indent=1, default=float))
for r in RUNS: print(r, round(e(r)), round(e(r, "local")), round(e(r, "S_khwaeng")), "peak", round(M[r]["peak_exposed_people"]), "h", M[r]["peak_hour"],
                     "pumped", round(M[r]["pumped_m3"]), "res", round(M[r]["mass_residual_m3"], 3), M[r]["snapshots"], "snaps", M[r]["wall_min"], "min")
